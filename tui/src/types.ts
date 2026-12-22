/**
 * Typed protocol matching `frontend_v4/server.py` HTTP/SSE endpoints.
 */

export type CartridgeName =
  | "python_core"
  | "python_algo"
  | "intel_8080"
  | "atmega328p"
  | (string & {});

export interface CartridgeManifest {
  name: string;
  description?: string;
  language?: string;
  vocab_size?: number;
  num_rules?: number;
}

export interface ServerStatus {
  ok: boolean;
  version: string;
  model: string;
  ollama: {
    connected: boolean;
    model_available: boolean;
    installed_models: string[];
    error?: string;
  };
  active_cartridge: string;
  cartridges: CartridgeManifest[];
}

export interface ExtractedSpecView {
  cartridge: string;
  io_spec?: unknown;
  fn_name?: string;
  arg_name?: string;
  arg_names?: string[];
  arg_types?: string[];
  return_type?: string;
  reason?: string;
}

export interface SolveReportView {
  cartridge: string;
  solved: boolean;
  code: string | null;
  passed: number;
  total: number;
  simulations: number;
  latency_ms: number;
  swap_ms: number;
  t_states?: string | null;
  error?: string | null;
}

export type StreamEvent =
  | { type: "status"; text: string }
  | { type: "thinking"; pass: number; delta: string }
  | { type: "spec"; spec: ExtractedSpecView }
  | { type: "swap"; cartridge: string; swap_ms: number }
  | { type: "result"; report: SolveReportView }
  | { type: "content"; pass: number; delta: string }
  | { type: "error"; error: string }
  | { type: "done"; elapsed_ms: number; rejected?: boolean };

export interface CartridgeHop {
  cartridge: string;
  swap_ms: number;
  timestamp: number;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  text: string;
  cartridge?: string;
  solved?: boolean;
  thinking?: string;
  error?: boolean;
}

export function cartridgeToFiletype(cartridge: string | undefined): string {
  switch (cartridge) {
    case "python_core":
    case "python_algo":
      return "python";
    case "intel_8080":
      return "nasm";
    case "atmega328p":
      return "c";
    default:
      return "python";
  }
}
