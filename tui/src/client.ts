import type { ServerStatus, StreamEvent } from "./types";

export class QuintessaClient {
  public readonly baseUrl: string;

  constructor(baseUrl = "http://127.0.0.1:7862") {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
  }

  async getStatus(signal?: AbortSignal): Promise<ServerStatus> {
    const res = await fetch(`${this.baseUrl}/api/status`, {
      method: "GET",
      signal,
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} from /api/status`);
    }
    return (await res.json()) as ServerStatus;
  }

  async swapCartridge(
    cartridge: string,
    signal?: AbortSignal,
  ): Promise<{ ok: boolean; cartridge: string; swap_ms: number }> {
    const res = await fetch(`${this.baseUrl}/api/swap`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cartridge }),
      signal,
    });
    const data = (await res.json()) as {
      ok?: boolean;
      cartridge?: string;
      swap_ms?: number;
      error?: string;
    };
    if (!res.ok || data.error) {
      throw new Error(data.error ?? `Swap failed (HTTP ${res.status})`);
    }
    return {
      ok: Boolean(data.ok),
      cartridge: data.cartridge ?? cartridge,
      swap_ms: Number(data.swap_ms ?? 0),
    };
  }

  async *streamPrompt(
    message: string,
    signal?: AbortSignal,
  ): AsyncGenerator<StreamEvent> {
    const res = await fetch(`${this.baseUrl}/api/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
      signal,
    });

    if (!res.ok || !res.body) {
      let detail = `HTTP ${res.status}`;
      try {
        const body = (await res.json()) as { error?: string };
        if (body.error) detail = body.error;
      } catch {
        // ignore non-JSON error bodies
      }
      throw new Error(`Stream request failed: ${detail}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() ?? "";

        for (const frame of frames) {
          const lines = frame.split("\n");
          for (const line of lines) {
            if (!line.startsWith("data:")) continue;
            const raw = line.slice(5).trim();
            if (!raw) continue;
            yield JSON.parse(raw) as StreamEvent;
          }
        }
      }
    } finally {
      reader.releaseLock();
    }
  }
}
