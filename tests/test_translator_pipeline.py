"""CPU-only unit tests for the Qwen2.5-Coder Translator SFT & LoRA/QLoRA pipeline."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import pytest

from cartridges.atmega328p.cartridge import Atmega328pCartridge
from cartridges.intel_8080.cartridge import Intel8080Cartridge
from cartridges.python_algo.cartridge import PythonAlgoCartridge
from cartridges.python_core.cartridge import PythonCoreCartridge
from scripts.generate_translator_data import (
    ALL_CARTRIDGES,
    _OOS_PROMPTS,
    generate_translator_dataset,
    write_jsonl,
)
from scripts.ollama_bridge import (
    build_compact_extraction_system_prompt,
    build_extraction_system_prompt,
    parse_extracted_spec,
)
from scripts.train_translator_qlora import (
    TranslatorTrainConfig,
    apply_cli_overrides,
    build_masked_sft_sample,
    format_chatml_messages,
    parse_args,
    render_modelfile,
    write_modelfile_atomic,
)


def test_translator_modules_have_no_hf_top_level_imports() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "import scripts.generate_translator_data\n"
                "import scripts.train_translator_qlora\n"
                "for mod in ('transformers', 'peft', 'bitsandbytes', 'datasets'):\n"
                "    assert mod not in sys.modules, f'Unexpected top-level import: {mod}'\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_generate_translator_dataset_validates_all_cartridges(tmp_path: Path) -> None:
    rows = generate_translator_dataset(
        num_per_cartridge=16,
        num_oos=10,
        num_pass3=10,
        seed=0,
    )
    assert len(rows) == 100

    counts = Counter((r["task_type"], r["cartridge"]) for r in rows)
    for cart_name in ALL_CARTRIDGES:
        assert counts[("pass1", cart_name)] == 16
    assert counts[("pass1", "none")] == 10
    assert sum(v for (tt, _c), v in counts.items() if tt == "pass3") == 10

    py_core = PythonCoreCartridge()
    py_algo = PythonAlgoCartridge()
    i8080 = Intel8080Cartridge()
    avr = Atmega328pCartridge()

    for row in rows:
        msgs = row["messages"]
        assert len(msgs) == 3
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        if row["task_type"] != "pass1":
            continue

        raw_json = msgs[-1]["content"]
        spec = parse_extracted_spec(raw_json, ALL_CARTRIDGES)
        assert spec.cartridge == row["cartridge"]

        if spec.cartridge == "python_core":
            parsed_core = py_core.parse_spec(json.dumps(spec.io_spec))
            # Spec hygiene: list-returning tasks always include [[], []]
            if parsed_core.io_examples and isinstance(parsed_core.io_examples[0][1], list):
                assert any(inp[0] == [] and out == [] for inp, out in parsed_core.io_examples)
        elif spec.cartridge == "python_algo":
            if isinstance(spec.io_spec, dict) and "spec" in spec.io_spec:
                py_algo.parse_spec(json.dumps(spec.io_spec))
            else:
                assert all(
                    isinstance(item, dict) and "inputs" in item and "output" in item
                    for item in spec.io_spec
                )
                py_algo.parse_spec(
                    json.dumps(
                        {
                            "io_examples": spec.io_spec,
                            "arg_types": list(spec.arg_types),
                            "return_type": spec.return_type,
                        }
                    )
                )
        elif spec.cartridge == "intel_8080":
            parsed_i80 = i8080.parse_spec(json.dumps(spec.io_spec))
            for (in_map,), out_map in parsed_i80.io_examples:
                for val in list(in_map.values()) + list(out_map.values()):
                    assert 0 <= int(val) <= 255
        elif spec.cartridge == "atmega328p":
            assert "directives" in spec.io_spec
            parsed = avr.parse_spec(json.dumps(spec.io_spec))
            assert len(parsed.constraints) >= 1
        elif spec.cartridge == "arduino_project":
            from cartridges.arduino_project.cartridge import ArduinoProjectCartridge

            ard_cart = ArduinoProjectCartridge()
            parsed_ard = ard_cart.parse_spec(json.dumps(spec.io_spec))
            assert parsed_ard.board == "arduino:avr:uno"

    # Verify JSONL writer round-trip
    out_file = write_jsonl(rows[:5], tmp_path / "sample.jsonl")
    loaded = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(loaded) == 5


def test_translator_config_and_cli_overrides() -> None:
    cfg = TranslatorTrainConfig.from_yaml("configs/translator_qlora.yaml")
    assert cfg.base_model == "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    assert cfg.max_seq_len == 896
    assert cfg.load_in_4bit is False
    assert cfg.lora_rank == 16
    assert cfg.lora_alpha == 32
    assert cfg.ollama_model_name == "quintessa-router:v5"

    args = parse_args(["--load-in-4bit", "--epochs", "5", "--rank", "32", "--lr", "1e-4"])
    updated = apply_cli_overrides(cfg, args)
    assert updated.load_in_4bit is True
    assert updated.epochs == 5
    assert updated.lora_rank == 32
    assert updated.lr == pytest.approx(1e-4)


def test_chatml_formatting_and_assistant_only_masking() -> None:
    messages = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "HI"},
        {"role": "assistant", "content": '{"cartridge": "none"}'},
    ]
    prompt = format_chatml_messages(messages[:-1], add_generation_prompt=True)
    assert "<|im_start|>system\nSYS<|im_end|>\n" in prompt
    assert "<|im_start|>user\nHI<|im_end|>\n" in prompt
    assert prompt.endswith("<|im_start|>assistant\n")

    def _byte_encode(text: str) -> list[int]:
        return [b for b in text.encode("utf-8")]

    sample = build_masked_sft_sample(messages, _byte_encode, max_seq_len=512)
    prompt_len = len(_byte_encode(prompt))
    comp_ids = _byte_encode(messages[-1]["content"] + "<|im_end|>\n")

    assert len(sample["input_ids"]) == len(sample["labels"]) == len(sample["attention_mask"])
    assert all(lbl == -100 for lbl in sample["labels"][:prompt_len])
    assert sample["labels"][prompt_len:] == comp_ids
    assert sample["input_ids"][prompt_len:] == comp_ids


def test_render_and_write_modelfile_atomic(tmp_path: Path) -> None:
    content = render_modelfile("checkpoints/translator_merged", temperature=0.05, num_ctx=2048)
    assert "FROM checkpoints/translator_merged" in content
    assert "PARAMETER temperature 0.05" in content
    assert "<|im_start|>" in content and "<|im_end|>" in content

    out_path = write_modelfile_atomic(content, tmp_path / "Modelfile")
    assert out_path.is_file()
    assert out_path.read_text(encoding="utf-8") == content
    assert not (tmp_path / "Modelfile.tmp").exists()


def test_prompts_and_oos_data_cover_near_miss_python_rejects() -> None:
    compact = build_compact_extraction_system_prompt(ALL_CARTRIDGES)
    full = build_extraction_system_prompt(ALL_CARTRIDGES)

    for prompt_text in (compact, full):
        assert "input()/print()" in prompt_text
        assert "without functions" in prompt_text
        assert "adding two numbers" in prompt_text

    oos_prompts = [p.lower() for p, _ in _OOS_PROMPTS]
    assert any("without functions" in p and "add two numbers" in p for p in oos_prompts)
    assert any("input()" in p for p in oos_prompts)
    assert any("without def" in p for p in oos_prompts)
