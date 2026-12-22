import type { SelectOption } from "@opentui/core";
import { THEME } from "../theme";

export interface PaletteCommand {
  id: string;
  label: string;
  description: string;
  action: () => void;
}

interface CommandPaletteProps {
  commands: PaletteCommand[];
  onSelect: (cmd: PaletteCommand) => void;
  onClose: () => void;
}

export function CommandPalette({ commands, onSelect }: CommandPaletteProps) {
  const options: SelectOption[] = commands.map((c) => ({
    name: c.label,
    description: c.description,
    value: c.id,
  }));

  return (
    <box
      position="absolute"
      top={4}
      left="15%"
      width="70%"
      height={Math.min(commands.length + 5, 16)}
      border
      borderStyle="double"
      borderColor={THEME.purpleBright}
      backgroundColor={THEME.bgOverlay}
      title="⌘ COMMAND PALETTE  (↑/↓ enter · esc close)"
      titleColor={THEME.purpleBright}
      paddingLeft={1}
      paddingRight={1}
      flexDirection="column"
      zIndex={50}
    >
      <select
        focused
        options={options}
        style={{ flexGrow: 1 }}
        backgroundColor={THEME.bgOverlay}
        focusedBackgroundColor={THEME.bgOverlay}
        textColor={THEME.text}
        focusedTextColor={THEME.text}
        selectedBackgroundColor={THEME.bgHighlight}
        selectedTextColor={THEME.purpleBright}
        descriptionColor={THEME.textMuted}
        selectedDescriptionColor={THEME.cyan}
        onSelect={(_, option) => {
          const found = commands.find((c) => c.id === option?.value);
          if (found) onSelect(found);
        }}
      />
    </box>
  );
}
