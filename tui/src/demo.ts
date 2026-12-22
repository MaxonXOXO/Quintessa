import type { ExtractedSpecView, SolveReportView, StreamEvent } from "./types";

export interface DemoScenario {
  id: string;
  prompt: string;
  cartridge: string;
  swap_ms: number;
  thinking: string;
  spec: ExtractedSpecView;
  report: SolveReportView;
  narration: string;
}

/**
 * Built-in 15-second showcase sequence matching Quintessa v4.4 README benchmarks:
 *   python_core -> intel_8080 -> atmega328p
 */
export const DEMO_SCENARIOS: DemoScenario[] = [
  {
    id: "python_core_sum_sq",
    prompt: "Write a function that returns the sum of squares of a list of integers.",
    cartridge: "python_core",
    swap_ms: 0.0,
    thinking:
      "Routing to python_core (single-list AST pipeline). Emitting zero-math symbolic spec: map(square) -> sum.",
    spec: {
      cartridge: "python_core",
      fn_name: "sum_of_squares",
      arg_name: "nums",
      io_spec: {
        spec: { op: "sum", input: { op: "map", fn: "square", arg: "nums" } },
      },
    },
    report: {
      cartridge: "python_core",
      solved: true,
      passed: 5,
      total: 5,
      simulations: 132,
      latency_ms: 317.0,
      swap_ms: 0.0,
      code: [
        "def sum_of_squares(nums: list[int]) -> int:",
        "    return sum(x * x for x in nums)",
      ].join("\n"),
    },
    narration:
      "Compiled a zero-math symbolic spec into a verified Python AST pipeline. All 5/5 deterministic sandbox tests passed in 132 MCTS simulations.",
  },
  {
    id: "intel_8080_twos_comp",
    prompt: "Compute the two's complement of register A on Intel 8080.",
    cartridge: "intel_8080",
    swap_ms: 14.8,
    thinking:
      "Hot-swapping LoRA adapter python_core -> intel_8080 (5.22 MB cached). Emitting register contract for A' = (~A + 1) & 0xFF.",
    spec: {
      cartridge: "intel_8080",
      fn_name: "twos_complement",
      io_spec: {
        directive: "twos_complement",
        target_reg: "A",
        preserve_flags: ["CY"],
      },
    },
    report: {
      cartridge: "intel_8080",
      solved: true,
      passed: 5,
      total: 5,
      simulations: 3,
      latency_ms: 53.0,
      swap_ms: 14.8,
      t_states: "16 T-states",
      code: [
        "; Intel 8080 two's complement of A (16 T-states)",
        "CMA          ; 4 T-states  - complement A (no flags)",
        "INR A        ; 5 T-states  - A <- A + 1 (CY preserved)",
        "HLT          ; 7 T-states  - halt",
      ].join("\n"),
    },
    narration:
      "Hot-swapped to intel_8080 in 14.8 ms. Verified authentic 8080 flag semantics (INR preserves CY) across 5/5 emulator runs in just 3 simulations.",
  },
  {
    id: "atmega328p_pwm",
    prompt: "Configure ATmega328P Timer0 Fast PWM on OC0A at 50% duty cycle.",
    cartridge: "atmega328p",
    swap_ms: 15.2,
    thinking:
      "Hot-swapping LoRA adapter intel_8080 -> atmega328p. Checking pin-conflict mask: PD6/OC0A free. Emitting register contract.",
    spec: {
      cartridge: "atmega328p",
      fn_name: "timer0_fast_pwm_50",
      io_spec: {
        peripheral: "TIMER0",
        mode: "FAST_PWM",
        pin: "OC0A_PD6",
        duty_pct: 50,
      },
    },
    report: {
      cartridge: "atmega328p",
      solved: true,
      passed: 4,
      total: 4,
      simulations: 6,
      latency_ms: 131.0,
      swap_ms: 15.2,
      code: [
        "#include <avr/io.h>",
        "",
        "void timer0_fast_pwm_50(void) {",
        "    DDRD  |= (1 << PD6);              /* OC0A output */",
        "    TCCR0A = (1 << COM0A1) | (1 << WGM01) | (1 << WGM00);",
        "    TCCR0B = (1 << CS01) | (1 << CS00); /* prescaler 64 */",
        "    OCR0A  = 127;                     /* 50% duty */",
        "}",
      ].join("\n"),
    },
    narration:
      "Hot-swapped to atmega328p in 15.2 ms with hardware pin-conflict masking active. Verified 4/4 AVR datasheet register contracts in 6 simulations.",
  },
];

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(new DOMException("Aborted", "AbortError"));
      },
      { once: true },
    );
  });
}

export function matchDemoScenario(prompt: string): DemoScenario {
  const lower = prompt.toLowerCase();
  if (lower.includes("8080") || lower.includes("complement") || lower.includes("asm")) {
    return DEMO_SCENARIOS[1];
  }
  if (lower.includes("atmega") || lower.includes("pwm") || lower.includes("avr") || lower.includes("timer")) {
    return DEMO_SCENARIOS[2];
  }
  return DEMO_SCENARIOS[0];
}

export async function* streamDemoScenario(
  scenario: DemoScenario,
  signal?: AbortSignal,
  paceMs = 1,
): AsyncGenerator<StreamEvent> {
  const t0 = performance.now();
  yield { type: "status", text: "quintessa-router:1.5b is extracting spec..." };
  await sleep(180 * paceMs, signal);

  yield { type: "thinking", pass: 1, delta: scenario.thinking };
  await sleep(220 * paceMs, signal);

  yield { type: "spec", spec: scenario.spec };
  await sleep(160 * paceMs, signal);

  yield { type: "status", text: `Hot-swapping cartridge -> ${scenario.cartridge}...` };
  await sleep(180 * paceMs, signal);

  yield { type: "swap", cartridge: scenario.cartridge, swap_ms: scenario.swap_ms };
  yield { type: "status", text: `Running MCTS verification on ${scenario.cartridge}...` };
  await sleep(320 * paceMs, signal);

  yield { type: "result", report: scenario.report };
  yield { type: "status", text: "Narrating verified result..." };

  const words = scenario.narration.split(" ");
  for (let i = 0; i < words.length; i++) {
    yield {
      type: "content",
      pass: 3,
      delta: (i === 0 ? "" : " ") + words[i],
    };
    await sleep(32 * paceMs, signal);
  }

  yield {
    type: "done",
    elapsed_ms: Math.round(performance.now() - t0),
  };
}
