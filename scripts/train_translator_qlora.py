"""LoRA / QLoRA fine-tuning pipeline for Qwen2.5-Coder-1.5B-Instruct (Quintessa Translator).

Pure-Python config, ChatML formatting, assistant-only loss masking, and Ollama Modelfile
helpers live at module level with ZERO HuggingFace/PEFT/PyTorch top-level imports so CPU
unit tests run cleanly without those optional dependencies installed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any, Callable, Sequence

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


@dataclass(frozen=True)
class TranslatorTrainConfig:
    """Hyperparameters loaded from configs/translator_qlora.yaml."""

    base_model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    max_seq_len: int = 1024
    load_in_4bit: bool = False
    gradient_checkpointing: bool = True

    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    epochs: int = 3
    batch_size: int = 2
    grad_accum_steps: int = 8
    lr: float = 2.0e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    log_every: int = 20
    eval_every: int = 100
    seed: int = 42

    train_path: str = "data/translator_sft_train.jsonl"
    val_path: str = "data/translator_sft_val.jsonl"

    adapter_dir: str = "checkpoints/translator_lora"
    merged_dir: str = "checkpoints/translator_merged"
    ollama_model_name: str = "quintessa-router:1.5b"
    modelfile_path: str = "checkpoints/Modelfile.quintessa-router"

    @classmethod
    def from_yaml(cls, path: str | Path) -> TranslatorTrainConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        m = raw.get("model", {})
        lora = raw.get("lora", {})
        tr = raw.get("training", {})
        data = raw.get("data", {})
        exp = raw.get("export", {})
        return cls(
            base_model=str(m.get("base_model", cls.base_model)),
            max_seq_len=int(m.get("max_seq_len", cls.max_seq_len)),
            load_in_4bit=bool(m.get("load_in_4bit", cls.load_in_4bit)),
            gradient_checkpointing=bool(
                m.get("gradient_checkpointing", cls.gradient_checkpointing)
            ),
            lora_rank=int(lora.get("rank", cls.lora_rank)),
            lora_alpha=int(lora.get("alpha", cls.lora_alpha)),
            lora_dropout=float(lora.get("dropout", cls.lora_dropout)),
            target_modules=tuple(str(x) for x in lora.get("target_modules", cls.target_modules)),
            epochs=int(tr.get("epochs", cls.epochs)),
            batch_size=int(tr.get("batch_size", cls.batch_size)),
            grad_accum_steps=int(tr.get("grad_accum_steps", cls.grad_accum_steps)),
            lr=float(tr.get("lr", cls.lr)),
            weight_decay=float(tr.get("weight_decay", cls.weight_decay)),
            warmup_ratio=float(tr.get("warmup_ratio", cls.warmup_ratio)),
            max_grad_norm=float(tr.get("max_grad_norm", cls.max_grad_norm)),
            log_every=int(tr.get("log_every", cls.log_every)),
            eval_every=int(tr.get("eval_every", cls.eval_every)),
            seed=int(tr.get("seed", cls.seed)),
            train_path=str(data.get("train_path", cls.train_path)),
            val_path=str(data.get("val_path", cls.val_path)),
            adapter_dir=str(exp.get("adapter_dir", cls.adapter_dir)),
            merged_dir=str(exp.get("merged_dir", cls.merged_dir)),
            ollama_model_name=str(exp.get("ollama_model_name", cls.ollama_model_name)),
            modelfile_path=str(exp.get("modelfile_path", cls.modelfile_path)),
        )


def format_chatml_messages(
    messages: Sequence[dict[str, str]],
    add_generation_prompt: bool = False,
) -> str:
    """Format messages using Qwen2.5 ChatML delimiters."""
    parts: list[str] = []
    for msg in messages:
        role = str(msg["role"]).strip()
        content = str(msg["content"])
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def build_masked_sft_sample(
    messages: Sequence[dict[str, str]],
    encode_fn: Callable[[str], list[int]],
    max_seq_len: int = 1024,
) -> dict[str, list[int]]:
    """Tokenize a single chat turn with assistant-only loss masking (-100 on prompt).

    All `system` + `user` + `<|im_start|>assistant\n` prefix tokens receive label `-100`.
    Only the final assistant completion + `<|im_end|>\n` tokens receive real label IDs.
    """
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError("SFT sample messages must end with an 'assistant' message")

    prompt_text = format_chatml_messages(messages[:-1], add_generation_prompt=True)
    completion_text = f"{messages[-1]['content']}<|im_end|>\n"

    prompt_ids = list(encode_fn(prompt_text))
    completion_ids = list(encode_fn(completion_text))

    if len(prompt_ids) + len(completion_ids) > max_seq_len:
        # Keep the full assistant completion if possible, otherwise truncate tail
        avail_prompt = max(0, max_seq_len - len(completion_ids))
        if avail_prompt == 0:
            prompt_ids = []
            completion_ids = completion_ids[:max_seq_len]
        else:
            # Keep the tail of the prompt so the user message is never truncated away
            prompt_ids = prompt_ids[-avail_prompt:]

    input_ids = prompt_ids + completion_ids
    labels = ([-100] * len(prompt_ids)) + completion_ids
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def render_modelfile(
    model_source: str,
    temperature: float = 0.05,
    num_ctx: int = 2048,
) -> str:
    """Render a ready-to-use Ollama Modelfile using Qwen2.5 ChatML template."""
    return (
        f"FROM {model_source}\n"
        "\n"
        f"PARAMETER temperature {temperature}\n"
        "PARAMETER top_p 0.9\n"
        f"PARAMETER num_ctx {int(num_ctx)}\n"
        'PARAMETER stop "<|im_start|>"\n'
        'PARAMETER stop "<|im_end|>"\n'
        "\n"
        'TEMPLATE """{{- if .System }}<|im_start|>system\n'
        "{{ .System }}<|im_end|>\n"
        "{{- end }}\n"
        "{{- range .Messages }}\n"
        "<|im_start|>{{ .Role }}\n"
        "{{ .Content }}<|im_end|>\n"
        "{{- end }}\n"
        '<|im_start|>assistant\n'
        '"""\n'
    )


def write_modelfile_atomic(content: str, path: str | Path) -> Path:
    """Atomically write an Ollama Modelfile (write to *.tmp, then os.replace)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, out)
    return out


def _write_json_atomic(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _import_training_stack(load_in_4bit: bool) -> tuple[Any, Any, Any, Any]:
    """Lazy-import torch, transformers, peft (and bitsandbytes only when 4-bit)."""
    try:
        import torch
        import transformers
        import peft
    except ImportError as exc:
        raise RuntimeError(
            "Missing fine-tuning dependencies. Install them inside .venv with:\n"
            "  .\\.venv\\Scripts\\pip.exe install transformers peft accelerate safetensors"
            + (" bitsandbytes" if load_in_4bit else "")
        ) from exc

    bnb = None
    if load_in_4bit:
        try:
            import bitsandbytes as bnb  # type: ignore[no-redef]
        except ImportError as exc:
            raise RuntimeError(
                "load_in_4bit=True requires bitsandbytes. Either pass --no-4bit "
                "(recommended on Windows bf16 RTX 3060 Ti) or install bitsandbytes."
            ) from exc

    return torch, transformers, peft, bnb


def _collate_sft_batch(
    batch: Sequence[dict[str, list[int]]],
    pad_token_id: int,
    device: Any,
    torch_mod: Any,
) -> dict[str, Any]:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids: list[list[int]] = []
    attn_mask: list[list[int]] = []
    labels: list[list[int]] = []

    for item in batch:
        pad = max_len - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_token_id] * pad)
        attn_mask.append(item["attention_mask"] + [0] * pad)
        labels.append(item["labels"] + [-100] * pad)

    return {
        "input_ids": torch_mod.tensor(input_ids, dtype=torch_mod.long, device=device),
        "attention_mask": torch_mod.tensor(attn_mask, dtype=torch_mod.long, device=device),
        "labels": torch_mod.tensor(labels, dtype=torch_mod.long, device=device),
    }


def _evaluate_val_loss(
    model: Any,
    val_samples: Sequence[dict[str, list[int]]],
    batch_size: int,
    pad_token_id: int,
    device: Any,
    torch_mod: Any,
) -> float:
    if not val_samples:
        return 0.0
    model.eval()
    losses: list[float] = []
    with torch_mod.no_grad():
        for start in range(0, len(val_samples), batch_size):
            batch = _collate_sft_batch(
                val_samples[start : start + batch_size], pad_token_id, device, torch_mod
            )
            out = model(**batch)
            losses.append(float(out.loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


def train_translator(
    cfg: TranslatorTrainConfig,
    resume_dir: Path | None = None,
    merge_out: Path | None = None,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run LoRA/QLoRA SFT training on Qwen2.5-Coder-1.5B-Instruct."""
    torch, transformers, peft, _bnb = _import_training_stack(cfg.load_in_4bit)

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        cfg.base_model, trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    def _encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False)

    train_rows = _load_jsonl(cfg.train_path)
    val_rows = _load_jsonl(cfg.val_path) if Path(cfg.val_path).is_file() else []

    train_samples = [
        build_masked_sft_sample(r["messages"], _encode, max_seq_len=cfg.max_seq_len)
        for r in train_rows
    ]
    val_samples = [
        build_masked_sft_sample(r["messages"], _encode, max_seq_len=cfg.max_seq_len)
        for r in val_rows
    ]
    if not train_samples:
        raise ValueError(f"No training examples found in {cfg.train_path}")

    model_kwargs: dict[str, Any] = {"trust_remote_code": False}
    if hasattr(transformers.PreTrainedModel, "set_use_kernels"):
        model_kwargs["use_kernels"] = False
    if cfg.load_in_4bit:
        model_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["device_map"] = "auto"
    else:
        dtype_key = "dtype" if hasattr(transformers.PreTrainedModel, "set_use_kernels") else "torch_dtype"
        model_kwargs[dtype_key] = compute_dtype if device.type == "cuda" else torch.float32

    base_model = transformers.AutoModelForCausalLM.from_pretrained(cfg.base_model, **model_kwargs)
    if hasattr(base_model, "set_use_kernels"):
        base_model.set_use_kernels(False)
    if cfg.load_in_4bit:
        base_model = peft.prepare_model_for_kbit_training(base_model)
    else:
        base_model.to(device)

    if cfg.gradient_checkpointing:
        if hasattr(base_model, "activation_checkpointing_enable"):
            base_model.activation_checkpointing_enable()
        else:
            base_model.gradient_checkpointing_enable()
        base_model.config.use_cache = False

    if resume_dir is not None and Path(resume_dir).is_dir():
        model = peft.PeftModel.from_pretrained(base_model, str(resume_dir), is_trainable=True)
    else:
        lora_cfg = peft.LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type=peft.TaskType.CAUSAL_LM,
            target_modules=list(cfg.target_modules),
        )
        model = peft.get_peft_model(base_model, lora_cfg)

    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train_samples) / (cfg.batch_size * cfg.grad_accum_steps))
    total_opt_steps = max(1, steps_per_epoch * cfg.epochs)
    if max_steps is not None and max_steps > 0:
        total_opt_steps = min(total_opt_steps, int(max_steps))
    warmup_steps = int(total_opt_steps * cfg.warmup_ratio)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    adapter_out = Path(cfg.adapter_dir)
    adapter_out.mkdir(parents=True, exist_ok=True)
    state_path = adapter_out / "trainer_state.json"

    rng = random.Random(cfg.seed)
    global_step = 0
    best_val_loss = float("inf")
    last_train_loss = 0.0
    model.train()

    for epoch in range(cfg.epochs):
        rng.shuffle(train_samples)
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        micro_count = 0

        for start in range(0, len(train_samples), cfg.batch_size):
            batch = _collate_sft_batch(
                train_samples[start : start + cfg.batch_size], pad_id, device, torch
            )
            out = model(**batch)
            loss = out.loss / cfg.grad_accum_steps
            loss.backward()
            running_loss += float(out.loss.item())
            micro_count += 1

            is_step_boundary = (micro_count % cfg.grad_accum_steps == 0) or (
                start + cfg.batch_size >= len(train_samples)
            )
            if is_step_boundary:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=cfg.max_grad_norm,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % cfg.log_every == 0 or global_step == 1:
                    avg_loss = running_loss / max(1, micro_count)
                    last_train_loss = avg_loss
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"epoch={epoch + 1}/{cfg.epochs} step={global_step}/{total_opt_steps} "
                        f"loss={avg_loss:.4f} lr={cur_lr:.2e}",
                        flush=True,
                    )

                if val_samples and (global_step % cfg.eval_every == 0):
                    val_loss = _evaluate_val_loss(
                        model, val_samples, cfg.batch_size, pad_id, device, torch
                    )
                    print(f"  [eval] step={global_step} val_loss={val_loss:.4f}", flush=True)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        model.save_pretrained(str(adapter_out))
                        tokenizer.save_pretrained(str(adapter_out))

                if max_steps is not None and max_steps > 0 and global_step >= int(max_steps):
                    break

        if max_steps is not None and max_steps > 0 and global_step >= int(max_steps):
            epoch_val = _evaluate_val_loss(model, val_samples, cfg.batch_size, pad_id, device, torch)
            print(
                f"reached max_steps={max_steps} | train_loss={running_loss / max(1, micro_count):.4f} "
                f"| val_loss={epoch_val:.4f}",
                flush=True,
            )
            if not val_samples or epoch_val <= best_val_loss:
                best_val_loss = epoch_val
                model.save_pretrained(str(adapter_out))
                tokenizer.save_pretrained(str(adapter_out))
            _write_json_atomic(
                {
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "best_val_loss": best_val_loss,
                    "last_train_loss": last_train_loss,
                },
                state_path,
            )
            break

        epoch_val = _evaluate_val_loss(model, val_samples, cfg.batch_size, pad_id, device, torch)
        print(
            f"epoch={epoch + 1}/{cfg.epochs} complete | train_loss={running_loss / max(1, micro_count):.4f} "
            f"| val_loss={epoch_val:.4f}",
            flush=True,
        )
        if not val_samples or epoch_val <= best_val_loss:
            best_val_loss = epoch_val
            model.save_pretrained(str(adapter_out))
            tokenizer.save_pretrained(str(adapter_out))

        _write_json_atomic(
            {
                "epoch": epoch + 1,
                "global_step": global_step,
                "best_val_loss": best_val_loss,
                "last_train_loss": last_train_loss,
            },
            state_path,
        )

    final_merged_path: str | None = None
    if merge_out is not None:
        merge_dir = Path(merge_out)
        merge_dir.mkdir(parents=True, exist_ok=True)
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merge_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merge_dir))
        # Ensure Ollama-compatible top-level config fields (transformers v5 nests rope_theta)
        cfg_file = merge_dir / "config.json"
        if cfg_file.is_file():
            cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
            if "dtype" in cfg_data and "torch_dtype" not in cfg_data:
                cfg_data["torch_dtype"] = cfg_data["dtype"]
            rope_params = cfg_data.get("rope_parameters")
            if "rope_theta" not in cfg_data and isinstance(rope_params, dict) and "rope_theta" in rope_params:
                cfg_data["rope_theta"] = rope_params["rope_theta"]
            cfg_file.write_text(json.dumps(cfg_data, indent=2), encoding="utf-8")
        final_merged_path = str(merge_dir)
        print(f"Merged full model saved to {merge_dir}")

    modelfile_src = final_merged_path or cfg.merged_dir
    write_modelfile_atomic(render_modelfile(modelfile_src), cfg.modelfile_path)
    print(f"Wrote Ollama Modelfile to {cfg.modelfile_path}")

    return {
        "adapter_dir": str(adapter_out),
        "merged_dir": final_merged_path,
        "best_val_loss": best_val_loss,
        "global_step": global_step,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fine-tune Qwen2.5-Coder-1.5B-Instruct as Quintessa's Translator LLM"
    )
    p.add_argument("--config", type=Path, default=Path("configs/translator_qlora.yaml"))
    p.add_argument("--base-model", type=str, default=None)
    p.add_argument("--train-data", type=str, default=None)
    p.add_argument("--val-data", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--merge-out", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use 4-bit QLoRA (requires bitsandbytes) vs native bf16 LoRA",
    )
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--rank", type=int, default=None)
    p.add_argument("--alpha", type=int, default=None)
    p.add_argument("--max-seq-len", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None, help="Stop cleanly after N optimizer steps")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--write-modelfile-only",
        action="store_true",
        help="Only emit the Ollama Modelfile without starting training",
    )
    return p.parse_args(argv)


def apply_cli_overrides(
    cfg: TranslatorTrainConfig,
    args: argparse.Namespace,
) -> TranslatorTrainConfig:
    overrides: dict[str, Any] = {}
    if args.base_model is not None:
        overrides["base_model"] = args.base_model
    if args.train_data is not None:
        overrides["train_path"] = args.train_data
    if args.val_data is not None:
        overrides["val_path"] = args.val_data
    if args.out_dir is not None:
        overrides["adapter_dir"] = args.out_dir
    if args.load_in_4bit is not None:
        overrides["load_in_4bit"] = bool(args.load_in_4bit)
    if args.epochs is not None:
        overrides["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        overrides["batch_size"] = int(args.batch_size)
    if args.grad_accum is not None:
        overrides["grad_accum_steps"] = int(args.grad_accum)
    if args.lr is not None:
        overrides["lr"] = float(args.lr)
    if args.rank is not None:
        overrides["lora_rank"] = int(args.rank)
    if args.alpha is not None:
        overrides["lora_alpha"] = int(args.alpha)
    if args.max_seq_len is not None:
        overrides["max_seq_len"] = int(args.max_seq_len)
    if args.seed is not None:
        overrides["seed"] = int(args.seed)
    return replace(cfg, **overrides) if overrides else cfg


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = TranslatorTrainConfig.from_yaml(args.config) if args.config.is_file() else TranslatorTrainConfig()
    cfg = apply_cli_overrides(cfg, args)

    if args.write_modelfile_only:
        src = str(args.merge_out) if args.merge_out is not None else cfg.merged_dir
        write_modelfile_atomic(render_modelfile(src), cfg.modelfile_path)
        print(f"Wrote Ollama Modelfile to {cfg.modelfile_path}")
        return 0

    train_translator(cfg, resume_dir=args.resume, merge_out=args.merge_out, max_steps=args.max_steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
