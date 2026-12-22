import React from "react";
import { THEME } from "../theme";
import type { CartridgeHop } from "../types";

interface CartridgeStripProps {
  hops: CartridgeHop[];
  activeCartridge: string;
}

export function CartridgeStrip({ hops, activeCartridge }: CartridgeStripProps) {
  const recent = hops.slice(-4);
  const lastHop = recent[recent.length - 1];

  return (
    <box
      title="CARTRIDGE CHAIN"
      border
      borderStyle="rounded"
      borderColor={THEME.borderFocused}
      backgroundColor={THEME.bgPanel}
      paddingLeft={1}
      paddingRight={1}
      flexDirection="column"
      height={4}
    >
      <text>
        {recent.length === 0 ? (
          <span fg={THEME.cartridgeColors[activeCartridge] ?? THEME.purple}>
            ● {activeCartridge}
          </span>
        ) : (
          recent.map((hop, idx) => {
            const isLast = idx === recent.length - 1;
            const color = THEME.cartridgeColors[hop.cartridge] ?? THEME.purple;
            return (
              <React.Fragment key={`${hop.cartridge}-${hop.timestamp}-${idx}`}>
                {idx > 0 ? <span fg={THEME.textDim}> → </span> : null}
                <span fg={isLast ? color : THEME.textMuted}>
                  {isLast ? `◆ ${hop.cartridge}` : hop.cartridge}
                </span>
              </React.Fragment>
            );
          })
        )}
      </text>
      <text>
        <span fg={THEME.textDim}>active: </span>
        <span fg={THEME.cartridgeColors[activeCartridge] ?? THEME.purpleBright}>
          {activeCartridge}
        </span>
        <span fg={THEME.textDim}>   swap: </span>
        <span fg={THEME.cyan}>
          {lastHop ? `${lastHop.swap_ms.toFixed(1)} ms` : "0.0 ms"}
        </span>
        <span fg={THEME.textDim}>   hops: </span>
        <span fg={THEME.purple}>{String(hops.length)}</span>
      </text>
    </box>
  );
}
