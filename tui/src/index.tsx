import { createCliRenderer, RGBA, SyntaxStyle } from "@opentui/core";
import { createRoot } from "@opentui/react";
import { App } from "./App";
import { SYNTAX_COLORS } from "./theme";

function parseArgs(argv: string[]) {
  let demo = false;
  let server = process.env.QUINTESSA_SERVER ?? "http://127.0.0.1:7862";

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--demo") {
      demo = true;
    } else if (arg === "--server" && argv[i + 1]) {
      server = argv[++i];
    } else if (arg === "--help" || arg === "-h") {
      console.log(
        [
          "Quintessa TUI (OpenTUI + React + Bun)",
          "",
          "Usage:",
          "  bun run src/index.tsx [options]",
          "",
          "Options:",
          "  --demo            Run built-in 15s showcase (python_core -> intel_8080 -> atmega328p)",
          "  --server <url>    Quintessa web server URL (default: http://127.0.0.1:7862)",
          "  -h, --help        Show this help",
        ].join("\n"),
      );
      process.exit(0);
    }
  }
  return { demo, server };
}

async function main() {
  const { demo, server } = parseArgs(process.argv.slice(2));
  const renderer = await createCliRenderer({ exitOnCtrlC: false });

  const syntaxStyle = SyntaxStyle.fromStyles(
    {
      keyword: { fg: RGBA.fromHex(SYNTAX_COLORS.keyword), bold: true },
      function: { fg: RGBA.fromHex(SYNTAX_COLORS.function) },
      string: { fg: RGBA.fromHex(SYNTAX_COLORS.string) },
      number: { fg: RGBA.fromHex(SYNTAX_COLORS.number) },
      comment: { fg: RGBA.fromHex(SYNTAX_COLORS.comment), italic: true },
      operator: { fg: RGBA.fromHex(SYNTAX_COLORS.operator) },
      type: { fg: RGBA.fromHex(SYNTAX_COLORS.type) },
      variable: { fg: RGBA.fromHex(SYNTAX_COLORS.variable) },
      punctuation: { fg: RGBA.fromHex(SYNTAX_COLORS.punctuation) },
      default: { fg: RGBA.fromHex(SYNTAX_COLORS.default) },
    },
    renderer.nativeScene!,
  );

  try {
    createRoot(renderer).render(
      <App serverUrl={server} initialDemo={demo} syntaxStyle={syntaxStyle} />,
    );
    await renderer.closed;
  } finally {
    renderer.destroy();
    syntaxStyle.destroy();
  }
}

void main();
