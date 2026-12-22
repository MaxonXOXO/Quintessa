/**
 * Quintessa deep-purple near-black theme palette.
 * Inspired by obsidian void + ultraviolet accents + crisp green VERIFIED state.
 */
export const THEME = {
  // Surfaces (deep blackish purple hierarchy)
  bg: "#090611",
  bgPanel: "#0F0A1B",
  bgElevated: "#171029",
  bgCode: "#0B0814",
  bgInput: "#120C21",
  bgOverlay: "#140D24",
  bgHighlight: "#241840",

  // Borders
  border: "#2D1E4D",
  borderFocused: "#8B5CF6",
  borderVerified: "#10B981",
  borderError: "#EF4444",

  // Text
  text: "#EDE9F8",
  textMuted: "#9F93BF",
  textDim: "#685B88",
  textInverse: "#090611",

  // Purple accents
  purple: "#A78BFA",
  purpleBright: "#C4B5FD",
  purpleDeep: "#7C3AED",
  magenta: "#E879F9",
  violetGlow: "#6D28D9",

  // Semantic
  verified: "#34D399",
  verifiedBg: "#062C22",
  warning: "#FBBF24",
  error: "#F87171",
  errorBg: "#310E14",
  info: "#818CF8",
  cyan: "#67E8F9",

  // Cartridge accent colors
  cartridgeColors: {
    python_core: "#A78BFA",
    python_algo: "#C084FC",
    intel_8080: "#FBBF24",
    atmega328p: "#67E8F9",
  } as Record<string, string>,
} as const;

export const SYNTAX_COLORS = {
  keyword: "#C084FC",
  function: "#A78BFA",
  string: "#6EE7B7",
  number: "#FCD34D",
  comment: "#685B88",
  operator: "#E879F9",
  type: "#67E8F9",
  variable: "#EDE9F8",
  punctuation: "#9F93BF",
  default: "#EDE9F8",
} as const;
