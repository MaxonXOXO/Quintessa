# Quintessa TUI (OpenTUI + React + Bun)

Deep-purple near-black terminal interface for Quintessa, built with `@opentui/react` + `@opentui/core` on Bun.

## Quickstart

### 1. 15-Second Showcase Mode (no GPU / Ollama needed)
```powershell
cd tui
bun install
bun run demo
```
Auto-plays the `python_core → intel_8080 → atmega328p` sequence with swap latencies, symbolic specs, simulation counts, and green `VERIFIED` syntax-highlighted code blocks.

### 2. Live Mode (talks to `frontend_v4/server.py`)
Terminal 1:
```powershell
.\.venv\Scripts\python.exe -u frontend_v4/server.py `
    --model quintessa-router:1.5b `
    --device cuda --amp-dtype bf16 --simulations 256
```

Terminal 2:
```powershell
cd tui
bun run start
# or point at a custom server:
bun run src/index.tsx --server http://127.0.0.1:7862
```

## Keybindings & Commands
- `Ctrl+K` — Open command palette (run showcase, hot-swap cartridges, toggle banner/thinking, switch LIVE/DEMO, clear, quit)
- `Ctrl+B` — Toggle logo + mascot banner
- `Ctrl+T` — Toggle Pass-1 thinking trace
- `Esc` — Close palette or abort active stream
- `Ctrl+C` — Quit
- Prompt commands: `:cartridge <name>`, `:demo`, `:clear`, `:help`, `:quit`

## Swapping Your Custom Logo & Mascot
- **Logo:** Edit `tui/src/assets/logo.ts` (`LOGO_LINES` and `LOGO_COMPACT`).
- **Mascot:** Edit `tui/src/assets/mascot.ts` (`MASCOT_PLACEHOLDER_LINES` and `MASCOT_CAPTION`).
- **Theme:** Edit `tui/src/theme.ts`.
