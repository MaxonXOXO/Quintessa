import type { SyntaxStyle } from "@opentui/core";
import { useKeyboard, useRenderer, useTerminalDimensions } from "@opentui/react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { LOGO_COMPACT, LOGO_LINES } from "./assets/logo";
import { MASCOT_CAPTION, MASCOT_ROWS } from "./assets/mascot";
import { CartridgeStrip } from "./components/CartridgeStrip";
import { CommandPalette, type PaletteCommand } from "./components/CommandPalette";
import { readSystemClipboard, writeSystemClipboard } from "./clipboard";
import { QuintessaClient } from "./client";
import { DEMO_SCENARIOS, matchDemoScenario, streamDemoScenario } from "./demo";
import { THEME } from "./theme";
import {
  cartridgeToFiletype,
  type CartridgeHop,
  type ChatMessage,
  type ExtractedSpecView,
  type ServerStatus,
  type SolveReportView,
  type StreamEvent,
} from "./types";

interface AppProps {
  serverUrl: string;
  initialDemo: boolean;
  syntaxStyle: SyntaxStyle;
}

const CARTRIDGES = ["python_core", "python_algo", "intel_8080", "atmega328p"];

let msgCounter = 0;
const nextId = () => `m_${++msgCounter}`;

export function App({ serverUrl, initialDemo, syntaxStyle }: AppProps) {
  const renderer = useRenderer();
  const { width, height } = useTerminalDimensions();
  const client = useMemo(() => new QuintessaClient(serverUrl), [serverUrl]);

  const [demoMode, setDemoMode] = useState(initialDemo);
  const [serverStatus, setServerStatus] = useState<ServerStatus | null>(null);
  const [connectionLabel, setConnectionLabel] = useState<string>(
    initialDemo ? "DEMO" : "CONNECTING",
  );
  const [activeCartridge, setActiveCartridge] = useState<string>("python_core");
  const [hops, setHops] = useState<CartridgeHop[]>([]);
  const [spec, setSpec] = useState<ExtractedSpecView | null>(null);
  const [report, setReport] = useState<SolveReportView | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: nextId(),
      role: "system",
      text: initialDemo
        ? "Demo mode active. Press Ctrl+K → 'Run 15s Showcase' or type a prompt below."
        : `Connected target: ${serverUrl}. Type a prompt, :demo, or press Ctrl+K.`,
    },
  ]);
  const [statusText, setStatusText] = useState<string>("Ready");
  const [isBusy, setIsBusy] = useState<boolean>(false);
  const [paletteOpen, setPaletteOpen] = useState<boolean>(false);
  const [showBanner, setShowBanner] = useState<boolean>(true);
  const [showThinking, setShowThinking] = useState<boolean>(false);
  const [inputValue, setInputValue] = useState<string>("");

  const abortRef = useRef<AbortController | null>(null);
  const demoStartedRef = useRef(false);

  const appendMessage = useCallback((msg: Omit<ChatMessage, "id">) => {
    const id = nextId();
    setMessages((prev) => [...prev, { ...msg, id }]);
    return id;
  }, []);

  const refreshStatus = useCallback(async () => {
    if (demoMode) {
      setConnectionLabel("DEMO");
      return;
    }
    try {
      const st = await client.getStatus();
      setServerStatus(st);
      setActiveCartridge(st.active_cartridge);
      setConnectionLabel(st.ollama.connected ? "LIVE" : "NO OLLAMA");
    } catch {
      setConnectionLabel("OFFLINE");
    }
  }, [client, demoMode]);

  useEffect(() => {
    refreshStatus();
  }, [refreshStatus]);

  const recordHop = useCallback((cartridge: string, swap_ms: number) => {
    setActiveCartridge(cartridge);
    setHops((prev) => [...prev, { cartridge, swap_ms, timestamp: Date.now() }]);
  }, []);

  const consumeEventStream = useCallback(
    async (stream: AsyncGenerator<StreamEvent>) => {
      const assistantId = nextId();
      setMessages((prev) => [
        ...prev,
        { id: assistantId, role: "assistant", text: "", thinking: "" },
      ]);

      for await (const ev of stream) {
        switch (ev.type) {
          case "status":
            setStatusText(ev.text);
            break;
          case "thinking":
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, thinking: (m.thinking ?? "") + ev.delta }
                  : m,
              ),
            );
            break;
          case "spec":
            setSpec(ev.spec);
            break;
          case "swap":
            recordHop(ev.cartridge, ev.swap_ms);
            break;
          case "result":
            setReport(ev.report);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      cartridge: ev.report.cartridge,
                      solved: ev.report.solved,
                    }
                  : m,
              ),
            );
            break;
          case "content":
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, text: m.text + ev.delta } : m,
              ),
            );
            break;
          case "error":
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, text: `Error: ${ev.error}`, error: true }
                  : m,
              ),
            );
            break;
          case "done":
            setStatusText(`Done in ${Math.round(ev.elapsed_ms)} ms`);
            break;
        }
      }
    },
    [recordHop],
  );

  const runPrompt = useCallback(
    async (raw: string) => {
      const prompt = raw.trim();
      if (!prompt || isBusy) return;

      // Built-in slash/colon commands (OpenCode-style quick actions)
      if (prompt.startsWith(":")) {
        const [cmd, arg] = prompt.slice(1).split(/\s+/, 2);
        if (cmd === "quit" || cmd === "q") {
          renderer.destroy();
          return;
        }
        if (cmd === "clear") {
          setMessages([]);
          setSpec(null);
          setReport(null);
          setHops([]);
          setStatusText("Cleared");
          return;
        }
        if (cmd === "cartridge" && arg) {
          await handleSwap(arg);
          return;
        }
        if (cmd === "demo") {
          await runShowcaseSequence();
          return;
        }
        if (cmd === "help") {
          appendMessage({
            role: "system",
            text: "Commands: :cartridge <name> | :demo | :clear | :help | :quit | Ctrl+K palette | Ctrl+B banner | Ctrl+T thinking",
          });
          return;
        }
        appendMessage({ role: "system", text: `Unknown command: ${prompt}` });
        return;
      }

      setShowBanner(false);
      appendMessage({ role: "user", text: prompt });
      setIsBusy(true);
      setStatusText("Starting...");
      const ac = new AbortController();
      abortRef.current = ac;

      try {
        if (demoMode) {
          const scenario = matchDemoScenario(prompt);
          await consumeEventStream(streamDemoScenario(scenario, ac.signal));
        } else {
          await consumeEventStream(client.streamPrompt(prompt, ac.signal));
        }
      } catch (err) {
        if ((err as Error)?.name !== "AbortError") {
          appendMessage({
            role: "system",
            error: true,
            text: `Request failed: ${(err as Error).message}. Tip: press Ctrl+K → Toggle Demo Mode.`,
          });
          setStatusText("Error");
        }
      } finally {
        setIsBusy(false);
        abortRef.current = null;
      }
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [isBusy, demoMode, client, renderer, appendMessage, consumeEventStream],
  );

  const handleSwap = useCallback(
    async (cartridge: string) => {
      if (isBusy) return;
      if (demoMode) {
        const fakeMs = cartridge === activeCartridge ? 0.0 : 14.2 + Math.random() * 2.5;
        recordHop(cartridge, Number(fakeMs.toFixed(1)));
        appendMessage({
          role: "system",
          text: `Swapped cartridge → ${cartridge} (${fakeMs.toFixed(1)} ms, demo)`,
        });
        setStatusText(`Active: ${cartridge}`);
        return;
      }
      setStatusText(`Swapping → ${cartridge}...`);
      try {
        const res = await client.swapCartridge(cartridge);
        recordHop(res.cartridge, res.swap_ms);
        appendMessage({
          role: "system",
          text: `Swapped cartridge → ${res.cartridge} (${res.swap_ms.toFixed(1)} ms)`,
        });
        setStatusText(`Active: ${res.cartridge}`);
      } catch (err) {
        appendMessage({
          role: "system",
          error: true,
          text: `Swap failed: ${(err as Error).message}`,
        });
        setStatusText("Swap failed");
      }
    },
    [isBusy, demoMode, activeCartridge, client, recordHop, appendMessage],
  );

  const runShowcaseSequence = useCallback(async () => {
    if (isBusy) return;
    setShowBanner(false);
    setHops([]);
    setMessages([]);
    setSpec(null);
    setReport(null);
    setIsBusy(true);
    const ac = new AbortController();
    abortRef.current = ac;

    try {
      for (const scenario of DEMO_SCENARIOS) {
        if (ac.signal.aborted) break;
        appendMessage({ role: "user", text: scenario.prompt });
        await consumeEventStream(streamDemoScenario(scenario, ac.signal, 1));
        await new Promise((r) => setTimeout(r, 700));
      }
      setStatusText("Showcase complete · python_core → intel_8080 → atmega328p");
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        setStatusText(`Showcase stopped: ${(err as Error).message}`);
      }
    } finally {
      setIsBusy(false);
      abortRef.current = null;
    }
  }, [isBusy, appendMessage, consumeEventStream]);

  // Auto-play the 15s showcase once when launched with --demo
  useEffect(() => {
    if (initialDemo && !demoStartedRef.current) {
      demoStartedRef.current = true;
      const timer = setTimeout(() => {
        void runShowcaseSequence();
      }, 900);
      return () => clearTimeout(timer);
    }
  }, [initialDemo, runShowcaseSequence]);

  const commands: PaletteCommand[] = useMemo(
    () => [
      {
        id: "demo",
        label: "▶ Run 15s Showcase Sequence",
        description: "python_core → intel_8080 → atmega328p",
        action: () => void runShowcaseSequence(),
      },
      ...CARTRIDGES.map((name) => ({
        id: `swap_${name}`,
        label: `◆ Swap Cartridge → ${name}`,
        description:
          name === activeCartridge ? "currently active" : "hot-swap LoRA adapter",
        action: () => void handleSwap(name),
      })),
      {
        id: "toggle_banner",
        label: showBanner ? "◰ Hide Logo / Mascot Banner" : "◰ Show Logo / Mascot Banner",
        description: "Ctrl+B",
        action: () => setShowBanner((v) => !v),
      },
      {
        id: "toggle_thinking",
        label: showThinking ? "◌ Hide Thinking Trace" : "◌ Show Thinking Trace",
        description: "Ctrl+T",
        action: () => setShowThinking((v) => !v),
      },
      {
        id: "toggle_mode",
        label: demoMode ? "● Switch to Live Server Mode" : "● Switch to Demo Mock Mode",
        description: demoMode ? serverUrl : "Run showcase without GPU/Ollama",
        action: () => {
          setDemoMode((v) => !v);
          setConnectionLabel(!demoMode ? "DEMO" : "CONNECTING");
        },
      },
      {
        id: "clear",
        label: "✕ Clear Session",
        description: "Reset narration, spec, and cartridge history",
        action: () => {
          setMessages([]);
          setSpec(null);
          setReport(null);
          setHops([]);
          setStatusText("Cleared");
        },
      },
      {
        id: "quit",
        label: "⏻ Quit Quintessa TUI",
        description: "Ctrl+Q",
        action: () => renderer.destroy(),
      },
    ],
    [
      runShowcaseSequence,
      activeCartridge,
      handleSwap,
      showBanner,
      showThinking,
      demoMode,
      serverUrl,
      renderer,
    ],
  );

  useKeyboard((key) => {
    if (key.ctrl && key.name === "q") {
      abortRef.current?.abort();
      renderer.destroy();
      return;
    }
    if (key.ctrl && key.name === "c") {
      const selected = renderer.getSelection()?.getSelectedText() ?? "";
      if (selected.length > 0) {
        const oscOk = renderer.copyToClipboardOSC52(selected);
        const sysOk = writeSystemClipboard(selected);
        renderer.clearSelection();
        setStatusText(
          oscOk || sysOk
            ? `Copied ${selected.length} char${selected.length === 1 ? "" : "s"}`
            : "Copy failed (no clipboard available)",
        );
      } else if (isBusy) {
        abortRef.current?.abort();
        setStatusText("Aborted");
      } else {
        setStatusText("Select text to copy (Ctrl+Q to quit)");
      }
      return;
    }
    if (key.ctrl && key.name === "v" && !paletteOpen) {
      const pasted = readSystemClipboard();
      if (pasted && pasted.length > 0) {
        const normalized = pasted.replace(/\r?\n/g, " ");
        setInputValue((prev) => prev + normalized);
        setStatusText(
          `Pasted ${normalized.length} char${normalized.length === 1 ? "" : "s"}`,
        );
      } else {
        setStatusText("Clipboard empty");
      }
      return;
    }
    if (key.ctrl && key.name === "k") {
      setPaletteOpen((v) => !v);
      return;
    }
    if (key.ctrl && key.name === "b") {
      setShowBanner((v) => !v);
      return;
    }
    if (key.ctrl && key.name === "t") {
      setShowThinking((v) => !v);
      return;
    }
    if (key.name === "escape") {
      if (paletteOpen) {
        setPaletteOpen(false);
      } else if (isBusy) {
        abortRef.current?.abort();
        setStatusText("Aborted");
      }
    }
  });

  const wideEnoughForBanner = width >= 98 && height >= 26;
  const specJson = useMemo(() => {
    if (!spec) return "// awaiting symbolic spec extraction...";
    return JSON.stringify(spec, null, 2);
  }, [spec]);

  const codeContent =
    report?.code ??
    "# Synthesized, deterministically verified code\n# will appear here with syntax highlighting.";
  const filetype = cartridgeToFiletype(report?.cartridge ?? activeCartridge);
  const badgeColor =
    connectionLabel === "LIVE"
      ? THEME.verified
      : connectionLabel === "DEMO"
        ? THEME.magenta
        : THEME.warning;

  return (
    <box
      flexDirection="column"
      width="100%"
      height="100%"
      backgroundColor={THEME.bg}
    >
      {/* Top Header Bar */}
      <box
        height={3}
        border
        borderStyle="single"
        borderColor={THEME.border}
        backgroundColor={THEME.bgPanel}
        paddingLeft={1}
        paddingRight={1}
        flexDirection="row"
        justifyContent="space-between"
        alignItems="center"
      >
        <text>
          <span fg={THEME.purpleBright}>
            <strong>{LOGO_COMPACT}</strong>
          </span>
          <span fg={THEME.textDim}>  neuro-symbolic engine</span>
        </text>
        <text>
          <span fg={THEME.textDim}>model: </span>
          <span fg={THEME.purple}>
            {demoMode ? "quintessa-router:1.5b" : (serverStatus?.model ?? "…")}
          </span>
          <span fg={THEME.textDim}>   cartridge: </span>
          <span fg={THEME.cartridgeColors[activeCartridge] ?? THEME.purple}>
            {activeCartridge}
          </span>
          <span fg={THEME.textDim}>   </span>
          <span fg={badgeColor}>
            <strong>[{connectionLabel}]</strong>
          </span>
        </text>
      </box>

      {/* Optional Swappable Logo + Mascot Welcome Banner */}
      {showBanner && wideEnoughForBanner ? (
        <box
          flexDirection="row"
          border
          borderStyle="rounded"
          borderColor={THEME.borderFocused}
          backgroundColor={THEME.bgPanel}
          paddingLeft={2}
          paddingRight={2}
          paddingTop={0}
          paddingBottom={0}
          height={16}
          justifyContent="space-between"
          alignItems="center"
        >
          <box flexDirection="column" justifyContent="center">
            {LOGO_LINES.map((line, i) => (
              <text key={i} fg={i < 3 ? THEME.purpleBright : THEME.purpleDeep}>
                {line}
              </text>
            ))}
            <text>
              <span fg={THEME.textMuted}>
                  Zero-math symbolic specs · LoRA hot-swap cartridges · Deterministic verification
              </span>
            </text>
          </box>
          <box flexDirection="column" alignItems="center">
            {MASCOT_ROWS.map((row, i) => (
              <text key={i}>
                {row.map((span, j) => (
                  <span key={j} fg={span.fg} bg={span.bg}>
                    {span.text}
                  </span>
                ))}
              </text>
            ))}
            <text fg={THEME.textDim}>{MASCOT_CAPTION}</text>
          </box>
        </box>
      ) : null}

      {/* Main Compact Split Screen */}
      <box flexDirection="row" flexGrow={1}>
        {/* LEFT PANE: Prompt + Concise Narration */}
        <box
          width="46%"
          flexDirection="column"
          border
          borderStyle="rounded"
          borderColor={THEME.border}
          backgroundColor={THEME.bgPanel}
          title="PROMPT & NARRATION"
          titleColor={THEME.purpleBright}
          paddingLeft={1}
          paddingRight={1}
        >
          <scrollbox flexGrow={1}>
            {messages.map((m) => {
              if (m.role === "user") {
                return (
                  <box
                    key={m.id}
                    marginBottom={1}
                    paddingLeft={1}
                    paddingRight={1}
                    backgroundColor={THEME.bgElevated}
                    border
                    borderStyle="single"
                    borderColor={THEME.borderFocused}
                  >
                    <text>
                      <span fg={THEME.purpleBright}>
                        <strong>› </strong>
                      </span>
                      <span fg={THEME.text}>{m.text}</span>
                    </text>
                  </box>
                );
              }
              if (m.role === "system") {
                return (
                  <box key={m.id} marginBottom={1}>
                    <text fg={m.error ? THEME.error : THEME.textDim}>
                      {m.error ? "✕ " : "· "}
                      {m.text}
                    </text>
                  </box>
                );
              }
              return (
                <box key={m.id} flexDirection="column" marginBottom={1}>
                  {showThinking && m.thinking ? (
                    <box
                      marginBottom={0}
                      paddingLeft={1}
                      border
                      borderStyle="single"
                      borderColor={THEME.border}
                    >
                      <text fg={THEME.textDim}>
                        <em>think: {m.thinking}</em>
                      </text>
                    </box>
                  ) : null}
                  <text>
                    <span fg={m.error ? THEME.error : THEME.purple}>
                      <strong>{m.solved ? "◆ " : "◇ "}</strong>
                    </span>
                    <span fg={m.error ? THEME.error : THEME.text}>
                      {m.text || "…"}
                    </span>
                  </text>
                </box>
              );
            })}
          </scrollbox>

          {/* Status line */}
          <box height={1} marginTop={0}>
            <text fg={isBusy ? THEME.magenta : THEME.textDim}>
              {isBusy ? "◉ " : "○ "}
              {statusText}
            </text>
          </box>

          {/* Input Bar */}
          <box
            height={3}
            border
            borderStyle="single"
            borderColor={isBusy ? THEME.border : THEME.borderFocused}
            backgroundColor={THEME.bgInput}
            paddingLeft={1}
            paddingRight={1}
          >
            <input
              focused={!paletteOpen}
              value={inputValue}
              placeholder="Ask Quintessa or type :demo, :cartridge intel_8080..."
              textColor={THEME.text}
              placeholderColor={THEME.textDim}
              cursorColor={THEME.purpleBright}
              backgroundColor={THEME.bgInput}
              focusedBackgroundColor={THEME.bgInput}
              onInput={setInputValue}
              onSubmit={(val) => {
                setInputValue("");
                void runPrompt(val);
              }}
            />
          </box>
        </box>

        {/* RIGHT PANE: Cartridge Badge + Symbolic Spec + Sim Telemetry + VERIFIED Code */}
        <box width="54%" flexDirection="column">
          <CartridgeStrip hops={hops} activeCartridge={activeCartridge} />

          {/* Extracted Symbolic Spec */}
          <box
            title="SYMBOLIC SPEC (PASS 1)"
            titleColor={THEME.purple}
            border
            borderStyle="rounded"
            borderColor={THEME.border}
            backgroundColor={THEME.bgCode}
            paddingLeft={1}
            paddingRight={1}
            height={9}
            flexDirection="column"
          >
            <code
              content={specJson}
              filetype="json"
              syntaxStyle={syntaxStyle}
              width="100%"
              height="100%"
            />
          </box>

          {/* Simulation Count & Verification Metrics */}
          <box
            height={3}
            border
            borderStyle="single"
            borderColor={report?.solved ? THEME.borderVerified : THEME.border}
            backgroundColor={report?.solved ? THEME.verifiedBg : THEME.bgPanel}
            paddingLeft={1}
            paddingRight={1}
            flexDirection="row"
            justifyContent="space-between"
            alignItems="center"
          >
            <text>
              {report?.solved ? (
                <span fg={THEME.verified}>
                  <strong>✓ VERIFIED {report.passed}/{report.total}</strong>
                </span>
              ) : report ? (
                <span fg={THEME.error}>
                  <strong>✕ UNVERIFIED {report.passed}/{report.total}</strong>
                </span>
              ) : (
                <span fg={THEME.textDim}>◇ AWAITING VERIFIER</span>
              )}
            </text>
            <text>
              <span fg={THEME.textDim}>sims: </span>
              <span fg={THEME.purpleBright}>
                {report ? String(report.simulations) : "—"}
              </span>
              <span fg={THEME.textDim}>  solve: </span>
              <span fg={THEME.cyan}>
                {report ? `${report.latency_ms.toFixed(0)} ms` : "—"}
              </span>
              {report?.t_states ? (
                <>
                  <span fg={THEME.textDim}>  </span>
                  <span fg={THEME.warning}>{report.t_states}</span>
                </>
              ) : null}
            </text>
          </box>

          {/* VERIFIED Syntax-Highlighted Code Block */}
          <box
            title={
              report?.solved
                ? `✓ VERIFIED · ${report.cartridge.toUpperCase()} (${filetype})`
                : `OUTPUT (${filetype})`
            }
            titleColor={report?.solved ? THEME.verified : THEME.textMuted}
            border
            borderStyle="rounded"
            borderColor={report?.solved ? THEME.borderVerified : THEME.border}
            backgroundColor={THEME.bgCode}
            paddingLeft={1}
            paddingRight={1}
            flexGrow={1}
          >
            <code
              content={codeContent}
              filetype={filetype}
              syntaxStyle={syntaxStyle}
              width="100%"
              height="100%"
            />
          </box>
        </box>
      </box>

      {/* Bottom Keybind Hint Bar */}
      <box
        height={1}
        paddingLeft={1}
        paddingRight={1}
        backgroundColor={THEME.bgPanel}
        flexDirection="row"
        justifyContent="space-between"
      >
        <text>
          <span fg={THEME.purpleBright}>Ctrl+K</span>
          <span fg={THEME.textDim}> palette  </span>
          <span fg={THEME.purpleBright}>Ctrl+B</span>
          <span fg={THEME.textDim}> banner  </span>
          <span fg={THEME.purpleBright}>Ctrl+T</span>
          <span fg={THEME.textDim}> thinking  </span>
          <span fg={THEME.purpleBright}>:demo</span>
          <span fg={THEME.textDim}> showcase  </span>
          <span fg={THEME.purpleBright}>Ctrl+C</span>
          <span fg={THEME.textDim}> copy  </span>
          <span fg={THEME.purpleBright}>Ctrl+V</span>
          <span fg={THEME.textDim}> paste  </span>
          <span fg={THEME.purpleBright}>Ctrl+Q</span>
          <span fg={THEME.textDim}> quit</span>
        </text>
        <text fg={THEME.textDim}>
          {demoMode ? "mock showcase stream" : serverUrl}
        </text>
      </box>

      {/* OpenCode-style Command Palette Overlay */}
      {paletteOpen ? (
        <CommandPalette
          commands={commands}
          onClose={() => setPaletteOpen(false)}
          onSelect={(cmd) => {
            setPaletteOpen(false);
            cmd.action();
          }}
        />
      ) : null}
    </box>
  );
}
