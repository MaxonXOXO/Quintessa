/**
 * Cross-platform clipboard helpers for the Quintessa TUI (Bun).
 * Uses native OS clipboard commands so Ctrl+C / Ctrl+V work reliably
 * on Windows Terminal, PowerShell, macOS, and Linux even when OSC 52
 * read/write is disabled.
 */

function spawnStdin(cmd: string[], text: string): boolean {
  try {
    const proc = Bun.spawnSync(cmd, {
      stdin: Buffer.from(text, "utf8"),
      stdout: "ignore",
      stderr: "ignore",
    });
    return proc.exitCode === 0;
  } catch {
    return false;
  }
}

function spawnRead(cmd: string[]): string | null {
  try {
    const proc = Bun.spawnSync(cmd, {
      stdin: "ignore",
      stdout: "pipe",
      stderr: "ignore",
    });
    if (proc.exitCode !== 0) return null;
    return proc.stdout.toString("utf8");
  } catch {
    return null;
  }
}

export function writeSystemClipboard(text: string): boolean {
  if (!text) return false;
  if (process.platform === "win32") {
    return (
      spawnStdin(["clip.exe"], text) ||
      spawnStdin(
        ["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value ($input -join \"`n\")"],
        text,
      )
    );
  }
  if (process.platform === "darwin") {
    return spawnStdin(["pbcopy"], text);
  }
  return (
    spawnStdin(["wl-copy"], text) ||
    spawnStdin(["xclip", "-selection", "clipboard"], text) ||
    spawnStdin(["xsel", "--clipboard", "--input"], text)
  );
}

export function readSystemClipboard(): string | null {
  if (process.platform === "win32") {
    const out = spawnRead([
      "powershell",
      "-NoProfile",
      "-Command",
      "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Get-Clipboard -Raw",
    ]);
    return out === null ? null : out.replace(/\r\n/g, "\n").replace(/\n$/, "");
  }
  if (process.platform === "darwin") {
    return spawnRead(["pbpaste"]);
  }
  return (
    spawnRead(["wl-paste", "--no-newline"]) ??
    spawnRead(["xclip", "-o", "-selection", "clipboard"]) ??
    spawnRead(["xsel", "--clipboard", "--output"])
  );
}
