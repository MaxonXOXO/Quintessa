(() => {
  "use strict";

  const state = {
    history: [],
    busy: false,
    lastLatex: "",
    lastBrain: null,
    selectedNodePos: null,
    thinkingChars: 0,
  };

  const $ = (id) => document.getElementById(id);

  const els = {
    hdrModel: $("hdr-model-badge"),
    hdrCkpt: $("hdr-ckpt-badge"),
    hdrLink: $("hdr-link-status"),
    hdrTokS: $("hdr-tok-s"),
    hdrLatency: $("hdr-latency"),
    btnScanlines: $("btn-scanlines"),
    btnReset: $("btn-reset"),
    chatRoundPill: $("chat-round-pill"),
    chatTranscript: $("chat-transcript"),
    chatForm: $("chat-form"),
    chatInput: $("chat-input"),
    btnSend: $("btn-send"),
    btnDirectSolve: $("btn-direct-solve"),
    astMetaPill: $("ast-meta-pill"),
    astSvg: $("ast-svg"),
    astEdges: $("ast-edges"),
    astNodes: $("ast-nodes"),
    astEmptyHint: $("ast-empty-hint"),
    astInspector: $("ast-node-inspector"),
    verifyBadge: $("verify-badge"),
    btnCopyLatex: $("btn-copy-latex"),
    latexResultBox: $("latex-result-box"),
    proofTraceBox: $("proof-trace-box"),
    mctsMetaPill: $("mcts-meta-pill"),
    scoreHeadVal: $("score-head-val"),
    scoreHeadMeter: $("score-head-meter"),
    canonMapVal: $("canon-map-val"),
    ruleDistList: $("rule-dist-list"),
    actionTableWrap: $("action-table-wrap"),
    thinkingMetaPill: $("thinking-meta-pill"),
    thinkingStream: $("thinking-stream"),
    sysStatusBadge: $("sys-status-badge"),
    stOllama: $("st-ollama"),
    stGemma: $("st-gemma"),
    stNet: $("st-net"),
    stMcts: $("st-mcts"),
    stKatex: $("st-katex"),
    kernelLogs: $("kernel-logs"),
  };

  function nowTime() {
    const d = new Date();
    return d.toTimeString().slice(0, 8);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function addLog(tag, msg, level = "info") {
    const row = document.createElement("div");
    row.className = "log-line";
    const tagCls = level === "warn" ? "warn" : level === "err" ? "err" : "";
    row.innerHTML =
      `<span class="log-ts">${nowTime()}</span>` +
      `<span class="log-tag ${tagCls}">[${escapeHtml(tag)}]</span>` +
      `<span class="log-msg">${escapeHtml(msg)}</span>`;
    els.kernelLogs.appendChild(row);
    els.kernelLogs.scrollTop = els.kernelLogs.scrollHeight;
  }

  function renderLatexInto(el, tex, displayMode = false) {
    if (window.katex && typeof window.katex.render === "function") {
      try {
        window.katex.render(tex, el, { displayMode, throwOnError: false });
        return;
      } catch (_) {
        // Fallback below
      }
    }
    el.textContent = tex;
  }

  function renderRichTextWithMath(container, rawText) {
    // Protect math blocks before basic inline markdown formatting
    const placeholders = [];
    const protect = (match) => {
      const idx = placeholders.length;
      placeholders.push(match);
      return `@@MATH_${idx}@@`;
    };

    let safe = String(rawText || "");
    safe = safe
      .replace(/\$\$[\s\S]*?\$\$/g, protect)
      .replace(/\\\[[\s\S]*?\\\]/g, protect)
      .replace(/\\\([\s\S]*?\\\)/g, protect)
      .replace(/\$(?!\s)([^$\n]+?)\$/g, protect);

    safe = escapeHtml(safe);

    // Code blocks & inline code
    safe = safe.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, _lang, code) => {
      return `<pre><code>${code}</code></pre>`;
    });
    safe = safe.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    safe = safe.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

    // Restore math blocks (escaped safely only for HTML tags)
    safe = safe.replace(/@@MATH_(\d+)@@/g, (_, idxStr) => {
      return escapeHtml(placeholders[Number(idxStr)] || "");
    });

    container.innerHTML = safe;

    if (typeof window.renderMathInElement === "function") {
      try {
        window.renderMathInElement(container, {
          delimiters: [
            { left: "$$", right: "$$", display: true },
            { left: "\\[", right: "\\]", display: true },
            { left: "$", right: "$", display: false },
            { left: "\\(", right: "\\)", display: false },
          ],
          throwOnError: false,
        });
      } catch (_) {
        // Ignore render glitches during partial streams
      }
    }
  }

  function appendChatMessage(role, title, bodyText, extraClass = "") {
    const card = document.createElement("div");
    card.className = `chat-msg ${extraClass}`;
    card.innerHTML = `
      <div class="msg-head">
        <span class="msg-role">${escapeHtml(title)}</span>
        <span class="msg-time">${nowTime()}</span>
      </div>
      <div class="msg-body"></div>
    `;
    const bodyEl = card.querySelector(".msg-body");
    if (role === "assistant") {
      renderRichTextWithMath(bodyEl, bodyText);
    } else {
      bodyEl.textContent = bodyText;
    }
    els.chatTranscript.appendChild(card);
    els.chatTranscript.scrollTop = els.chatTranscript.scrollHeight;
    return bodyEl;
  }

  function buildSegmentMeter(score) {
    const total = 20;
    const filled = Math.max(0, Math.min(total, Math.round(score * total)));
    els.scoreHeadMeter.innerHTML = "";
    for (let i = 0; i < total; i++) {
      const cell = document.createElement("div");
      const warnClass = score < 0.35 ? "warn" : "on";
      cell.className = "seg-cell" + (i < filled ? ` ${warnClass}` : "");
      els.scoreHeadMeter.appendChild(cell);
    }
  }

  function renderBrain(brain) {
    state.lastBrain = brain;
    state.selectedNodePos = null;

    if (!brain || !brain.ok) {
      els.astMetaPill.textContent = "INSPECT ERROR";
      els.astInspector.innerHTML = `<span class="st-err">${escapeHtml(
        (brain && brain.error) || "Failed to inspect AST"
      )}</span>`;
      return;
    }

    const score = Number(brain.score_head || 0);
    els.scoreHeadVal.textContent = score.toFixed(3);
    buildSegmentMeter(score);

    const mapStr = (brain.symbol_map || [])
      .map((m) => `${m.original}->${m.canonical}`)
      .join(", ");
    els.canonMapVal.textContent = mapStr || "--";

    const mcts = brain.mcts_summary || {};
    els.mctsMetaPill.textContent = `${mcts.simulations_run || 0}/${mcts.budget || 0} SIMS · ${mcts.nodes_expanded || 0} EXP`;
    els.astMetaPill.textContent = `LEN ${brain.seq_len}/${brain.max_seq_len} · ${mcts.legal_action_count || 0} LEGAL`;

    // Rule distribution bars
    const rules = brain.rule_distribution || [];
    if (rules.length === 0) {
      els.ruleDistList.innerHTML = `<div class="dim">NO LEGAL RULES</div>`;
    } else {
      els.ruleDistList.innerHTML = rules
        .slice(0, 6)
        .map((r) => {
          const pct = Math.max(0, Math.min(100, r.prob * 100));
          return `
            <div class="rule-bar-row">
              <span class="rule-bar-name" title="${escapeHtml(r.rule)}">${escapeHtml(r.rule)}</span>
              <div class="rule-bar-track"><div class="rule-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
              <span class="rule-bar-pct">${pct.toFixed(1)}%</span>
            </div>
          `;
        })
        .join("");
    }

    // Top actions table (System 1 prior vs System 2 MCTS visits)
    const actions = brain.top_actions || [];
    if (actions.length === 0) {
      els.actionTableWrap.innerHTML = `<div class="dim">NO ACTIONS</div>`;
    } else {
      const rows = actions
        .slice(0, 8)
        .map((a) => {
          const pathStr = `[${(a.ast_path || []).join(",")}]`;
          return `
            <tr>
              <td>${escapeHtml(a.node_token)} <span class="dim">${escapeHtml(pathStr)}</span></td>
              <td class="st-ok">${escapeHtml(a.rule)}</td>
              <td>${(a.prior_prob * 100).toFixed(1)}%</td>
              <td>${a.mcts_visits} (${(a.mcts_prob * 100).toFixed(0)}%)</td>
            </tr>
          `;
        })
        .join("");
      els.actionTableWrap.innerHTML = `
        <table class="action-table">
          <thead>
            <tr><th>NODE</th><th>RULE</th><th>S1 PRIOR</th><th>MCTS</th></tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    }

    drawAstWireframe(brain.ast_nodes || []);
  }

  function drawAstWireframe(nodes) {
    els.astEdges.innerHTML = "";
    els.astNodes.innerHTML = "";
    if (!nodes.length) {
      els.astEmptyHint.style.display = "block";
      return;
    }
    els.astEmptyHint.style.display = "none";

    // Build tree children map (excluding <CLS> at 0 or showing <CLS> as root)
    const byPos = new Map();
    const children = new Map();
    nodes.forEach((n) => {
      byPos.set(n.pos, n);
      children.set(n.pos, []);
    });
    nodes.forEach((n) => {
      if (n.parent_idx >= 0 && children.has(n.parent_idx)) {
        children.get(n.parent_idx).push(n.pos);
      }
    });

    // Assign x coordinates via leaf-order layout
    let nextLeafX = 0;
    const xMap = new Map();
    function layout(pos) {
      const ch = children.get(pos) || [];
      if (ch.length === 0) {
        xMap.set(pos, nextLeafX);
        nextLeafX += 1;
        return xMap.get(pos);
      }
      const xs = ch.map(layout);
      const mid = (xs[0] + xs[xs.length - 1]) / 2;
      xMap.set(pos, mid);
      return mid;
    }
    layout(0);

    const maxDepth = Math.max(...nodes.map((n) => n.depth), 1);
    const leafCount = Math.max(nextLeafX, 1);
    const width = Math.max(760, leafCount * 76 + 80);
    const height = Math.max(260, (maxDepth + 1) * 52 + 40);
    els.astSvg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    const xPad = 48;
    const yPad = 32;
    const xSpan = width - xPad * 2;
    const yStep = maxDepth > 0 ? (height - yPad * 2) / maxDepth : 40;

    const coords = new Map();
    nodes.forEach((n) => {
      const lx = xMap.get(n.pos) ?? 0;
      const cx = leafCount === 1 ? width / 2 : xPad + (lx / (leafCount - 1)) * xSpan;
      const cy = yPad + n.depth * yStep;
      coords.set(n.pos, { cx, cy });
    });

    // Draw edges
    const svgNS = "http://www.w3.org/2000/svg";
    nodes.forEach((n) => {
      if (n.parent_idx < 0 || !coords.has(n.parent_idx)) return;
      const p = coords.get(n.parent_idx);
      const c = coords.get(n.pos);
      const line = document.createElementNS(svgNS, "path");
      const midY = (p.cy + c.cy) / 2;
      line.setAttribute("d", `M ${p.cx} ${p.cy} C ${p.cx} ${midY}, ${c.cx} ${midY}, ${c.cx} ${c.cy}`);
      line.setAttribute("fill", "none");
      const active = n.total_prob > 0.05;
      line.setAttribute("stroke", active ? "#48e5ca" : "#1c4a37");
      line.setAttribute("stroke-width", active ? "1.6" : "1.1");
      if (active) line.setAttribute("filter", "url(#glow-green)");
      els.astEdges.appendChild(line);
    });

    // Identify top-2 target nodes for callout tags
    const sortedTargets = [...nodes]
      .filter((n) => n.total_prob > 0.01)
      .sort((a, b) => b.total_prob - a.total_prob)
      .slice(0, 2)
      .map((n) => n.pos);

    nodes.forEach((n) => {
      const { cx, cy } = coords.get(n.pos);
      const g = document.createElementNS(svgNS, "g");
      g.setAttribute("class", "ast-node-group");
      g.dataset.pos = String(n.pos);

      const boxW = Math.max(40, Math.min(82, n.token.length * 8 + 16));
      const boxH = 22;
      const rect = document.createElementNS(svgNS, "rect");
      rect.setAttribute("class", "node-box");
      rect.setAttribute("x", String(cx - boxW / 2));
      rect.setAttribute("y", String(cy - boxH / 2));
      rect.setAttribute("width", String(boxW));
      rect.setAttribute("height", String(boxH));
      rect.setAttribute("rx", "2");

      const isTarget = n.total_prob > 0.05;
      const fillAlpha = Math.min(0.45, 0.08 + n.total_prob * 0.6);
      rect.setAttribute("fill", isTarget ? `rgba(92,247,164,${fillAlpha.toFixed(2)})` : "#06110c");
      rect.setAttribute("stroke", isTarget ? "#5cf7a4" : "#245740");
      rect.setAttribute("stroke-width", isTarget ? "1.5" : "1");
      if (isTarget) rect.setAttribute("filter", "url(#glow-green)");

      const label = document.createElementNS(svgNS, "text");
      label.setAttribute("x", String(cx));
      label.setAttribute("y", String(cy + 4));
      label.setAttribute("text-anchor", "middle");
      label.setAttribute("fill", isTarget ? "#b8ffda" : "#7dc29e");
      label.setAttribute("font-size", "10.5");
      label.setAttribute("font-weight", isTarget ? "700" : "500");
      label.textContent = n.token;

      g.appendChild(rect);
      g.appendChild(label);

      if (sortedTargets.includes(n.pos) && n.top_rule) {
        const badge = document.createElementNS(svgNS, "text");
        badge.setAttribute("x", String(cx));
        badge.setAttribute("y", String(cy - 15));
        badge.setAttribute("text-anchor", "middle");
        badge.setAttribute("fill", "#48e5ca");
        badge.setAttribute("font-size", "8.5");
        badge.textContent = `${n.top_rule} ${(n.max_prob * 100).toFixed(0)}%`;
        g.appendChild(badge);
      }

      g.addEventListener("click", () => selectAstNode(n, g));
      els.astNodes.appendChild(g);
    });

    // Auto-select top target node or root integral
    const defaultNode =
      nodes.find((n) => n.pos === sortedTargets[0]) || nodes[1] || nodes[0];
    const defaultGroup = els.astNodes.querySelector(`[data-pos="${defaultNode.pos}"]`);
    if (defaultNode && defaultGroup) {
      selectAstNode(defaultNode, defaultGroup);
    }
  }

  function selectAstNode(node, groupEl) {
    els.astNodes.querySelectorAll(".ast-node-group.selected").forEach((el) => {
      el.classList.remove("selected");
    });
    groupEl.classList.add("selected");
    state.selectedNodePos = node.pos;

    const topRules = (node.legal_actions || [])
      .slice(0, 3)
      .map((a) => `${a.rule}:${(a.prob * 100).toFixed(1)}%`)
      .join(" | ");

    els.astInspector.innerHTML = `
      <span>NODE <strong>${escapeHtml(node.token)}</strong> @ [${(node.ast_path || []).join(",")}] · ||h||=${node.hidden_norm}</span>
      <span id="ast-subexpr-katex" class="latex-math"></span>
      <span class="st-ok">${escapeHtml(topRules || "NO LEGAL RULES")}</span>
    `;
    const mathEl = $("ast-subexpr-katex");
    if (mathEl) {
      renderLatexInto(mathEl, node.subexpr_latex || node.subexpr, false);
    }
  }

  function renderSolveResult(res) {
    if (!res) return;
    const verified = Boolean(res.solved && res.verified);

    els.verifyBadge.textContent = verified ? "VERIFIED [SYMPY]" : "UNSOLVED";
    els.verifyBadge.className = "badge " + (verified ? "badge-green" : "badge-red");

    const vars = res.variables || ["x"];
    const diffStr = vars.map((v) => `\\, d${v}`).join(" ");
    const integrandTex =
      state.lastBrain && state.lastBrain.ok && state.lastBrain.integrand_latex
        ? state.lastBrain.integrand_latex
        : String(res.integrand || "").replace(/\*\*/g, "^").replace(/\*/g, " ");
    const integralPrefix = vars.map(() => "\\int").join(" ");

    els.latexResultBox.innerHTML = "";
    const rowIn = document.createElement("div");
    rowIn.className = "latex-row";
    rowIn.innerHTML = `<span class="latex-tag">INTEGRAND</span><span class="latex-math" id="lx-in"></span>`;
    els.latexResultBox.appendChild(rowIn);
    renderLatexInto(rowIn.querySelector("#lx-in"), `${integralPrefix} ${integrandTex} ${diffStr}`, false);

    if (verified && res.latex) {
      state.lastLatex = `${res.latex} + C`;
      els.btnCopyLatex.disabled = false;

      const rowOut = document.createElement("div");
      rowOut.className = "latex-row";
      rowOut.innerHTML = `<span class="latex-tag">ANTIDERIVATIVE</span><span class="latex-math" id="lx-out"></span>`;
      els.latexResultBox.appendChild(rowOut);
      renderLatexInto(rowOut.querySelector("#lx-out"), `${res.latex} + C`, false);
    } else {
      state.lastLatex = "";
      els.btnCopyLatex.disabled = true;
      const rowErr = document.createElement("div");
      rowErr.className = "latex-row";
      rowErr.innerHTML = `<span class="latex-tag">STATUS</span><span class="st-err">${escapeHtml(
        res.error || "Could not verify antiderivative"
      )}</span>`;
      els.latexResultBox.appendChild(rowErr);
    }

    // Proof trace steps
    const steps = res.steps || [];
    els.proofTraceBox.innerHTML = "";
    if (!steps.length) {
      els.proofTraceBox.innerHTML = `<div class="dim">NO PROOF TRACE STEPS</div>`;
    } else {
      steps.forEach((st) => {
        const div = document.createElement("div");
        div.className = "proof-step";
        div.innerHTML = `
          <span class="proof-idx">${String(st.step).padStart(2, "0")}</span>
          <span class="proof-rule">${escapeHtml(st.rule)}</span>
          <span class="proof-expr"></span>
        `;
        renderLatexInto(div.querySelector(".proof-expr"), st.latex || st.expr, false);
        els.proofTraceBox.appendChild(div);
      });
    }
  }

  function appendThinkingText(text, isRoundHeader = false) {
    if (state.thinkingChars === 0 && !isRoundHeader) {
      els.thinkingStream.innerHTML = "";
    }
    if (isRoundHeader) {
      if (state.thinkingChars === 0 && els.thinkingStream.querySelector(".dim")) {
        els.thinkingStream.innerHTML = "";
      }
      const sep = document.createElement("div");
      sep.className = "think-round-sep";
      sep.textContent = text;
      els.thinkingStream.appendChild(sep);
    } else {
      const span = document.createTextNode(text);
      els.thinkingStream.appendChild(span);
      state.thinkingChars += text.length;
      els.thinkingMetaPill.textContent = `${state.thinkingChars} CHARS`;
    }
    els.thinkingStream.scrollTop = els.thinkingStream.scrollHeight;
  }

  function setBusy(flag, label = "IDLE") {
    state.busy = flag;
    els.btnSend.disabled = flag;
    els.btnDirectSolve.disabled = flag;
    els.chatInput.disabled = flag;
    els.chatRoundPill.textContent = label;
  }

  async function runDirectSolve(integrand, variables = ["x"]) {
    if (state.busy) return;
    setBusy(true, "SOLVING DIRECT");
    appendChatMessage("user", "DIRECT>", `/solve ${integrand} (vars=${variables.join(",")})`, "msg-user");
    addLog("SOLVE", `Direct Quintessa solve: ${integrand} [${variables.join(",")}]`);

    try {
      const resp = await fetch("/api/solve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ integrand, variables }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }
      if (data.brain) renderBrain(data.brain);
      if (data.result) {
        renderSolveResult(data.result);
        const r = data.result;
        const summary = r.solved && r.verified
          ? `Verified: $$${r.latex} + C$$ (${r.steps.length} steps, ${r.simulations_run} MCTS sims)`
          : `Unsolved: ${r.error || "budget exhausted"} (${r.simulations_run} sims)`;
        appendChatMessage("assistant", "QUINTESSA>", summary, "msg-assistant");
        addLog("MCTS", r.solved ? `Verified in ${r.simulations_run} sims` : `Unsolved (${r.simulations_run} sims)`, r.solved ? "info" : "warn");
      }
    } catch (err) {
      appendChatMessage("error", "ERR>", String(err), "msg-error");
      addLog("ERR", String(err), "err");
    } finally {
      setBusy(false, "IDLE");
      els.chatInput.focus();
    }
  }

  async function runChatStream(message) {
    if (state.busy) return;
    setBusy(true, "STREAMING");

    appendChatMessage("user", "YOU>", message, "msg-user");
    addLog("CHAT", `Prompt sent (${message.length} chars)`);

    // Reset thinking panel for the new turn
    els.thinkingStream.innerHTML = "";
    state.thinkingChars = 0;
    els.thinkingMetaPill.textContent = "0 CHARS";

    let assistantBodyEl = null;
    let rawContent = "";
    let currentRound = 0;

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, history: state.history }),
      });
      if (!resp.ok || !resp.body) {
        const txt = await resp.text();
        throw new Error(txt || `HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const lines = frame.split("\n").filter((l) => l.startsWith("data: "));
          for (const line of lines) {
            let ev;
            try {
              ev = JSON.parse(line.slice(6));
            } catch (_) {
              continue;
            }

            if (ev.type === "round_start") {
              currentRound = ev.round;
              rawContent = "";
              assistantBodyEl = null;
              els.chatRoundPill.textContent = `ROUND ${currentRound}`;
              appendThinkingText(`--- ROUND ${String(currentRound).padStart(2, "0")} // DELIBERATION ---`, true);
              addLog("GEMMA", `Starting inference round ${currentRound}`);
            } else if (ev.type === "thinking") {
              appendThinkingText(ev.delta || "");
            } else if (ev.type === "content") {
              if (!assistantBodyEl) {
                assistantBodyEl = appendChatMessage("assistant", "GEMMA 4>", "", "msg-assistant");
              }
              rawContent += ev.delta || "";
              assistantBodyEl.textContent = rawContent;
              els.chatTranscript.scrollTop = els.chatTranscript.scrollHeight;
            } else if (ev.type === "tool_call") {
              const argsJson = JSON.stringify(ev.arguments || {});
              appendChatMessage("tool", "TOOL CALL>", `${ev.name}(${argsJson})`, "msg-tool");
              addLog("TOOL", `Gemma invoked ${ev.name}(${argsJson})`);
            } else if (ev.type === "quintessa_brain") {
              renderBrain(ev.brain);
              addLog("NET", `System-1 ScoreHead=${Number(ev.brain.score_head || 0).toFixed(3)}, AST len=${ev.brain.seq_len}`);
            } else if (ev.type === "tool_result") {
              renderSolveResult(ev.result);
              const r = ev.result;
              const status = r.solved && r.verified ? "VERIFIED" : "UNSOLVED";
              addLog("VERIFIER", `${status}: ${r.antiderivative || r.error} (${r.simulations_run} sims)`, r.solved ? "info" : "warn");
            } else if (ev.type === "done") {
              if (Array.isArray(ev.history)) {
                state.history = ev.history;
              }
              if (assistantBodyEl) {
                renderRichTextWithMath(assistantBodyEl, ev.reply || rawContent);
              } else if (ev.reply) {
                appendChatMessage("assistant", "GEMMA 4>", ev.reply, "msg-assistant");
              }
              if (state.thinkingChars === 0) {
                appendThinkingText("(No explicit thinking tokens emitted for this turn.)");
              }
              if (ev.stats) {
                els.hdrTokS.textContent = `${Number(ev.stats.tok_per_s || 0).toFixed(1)} TOK/S`;
                els.hdrLatency.textContent = `${Number(ev.stats.elapsed_s || 0).toFixed(2)} S`;
                addLog("DONE", `Completed in ${ev.stats.elapsed_s}s (${ev.stats.eval_tokens} eval tok)`);
              }
            } else if (ev.type === "error") {
              appendChatMessage("error", "ERR>", ev.error || "Unknown error", "msg-error");
              addLog("ERR", ev.error || "Unknown error", "err");
            }
          }
        }
      }
    } catch (err) {
      appendChatMessage("error", "ERR>", String(err), "msg-error");
      addLog("ERR", String(err), "err");
    } finally {
      setBusy(false, "IDLE");
      els.chatInput.focus();
    }
  }

  async function refreshStatus() {
    try {
      const resp = await fetch("/api/status");
      const data = await resp.json();
      els.hdrModel.textContent = `MODEL: ${data.gemma_model || "--"}`;
      const ckptName = String(data.ckpt_path || "--").split(/[\\/]/).pop();
      els.hdrCkpt.textContent = `CKPT: ${ckptName}`;

      const ol = data.ollama || {};
      const connected = Boolean(ol.connected);
      const hasModel = Boolean(ol.model_available);

      els.hdrLink.textContent = connected ? (hasModel ? "ESTABLISHED" : "MODEL MISSING") : "OFFLINE";
      els.hdrLink.className = "kv-val " + (connected && hasModel ? "status-ok" : connected ? "status-warn" : "status-err");

      els.stOllama.textContent = connected ? "CONNECTED" : "OFFLINE";
      els.stOllama.className = "st-val " + (connected ? "st-ok" : "st-err");

      els.stGemma.textContent = data.gemma_model || "--";
      els.stGemma.className = "st-val " + (hasModel ? "st-ok" : "st-warn");

      const q = data.quintessa || {};
      els.stNet.textContent = `${q.n_layers}L / ${q.d_model}D / ${q.n_heads}H`;
      els.stNet.className = "st-val st-ok";

      els.stMcts.textContent = `${q.num_simulations} SIMS / ${String(q.device || "cpu").toUpperCase()}`;
      els.stMcts.className = "st-val st-ok";

      const katexReady = Boolean(window.katex);
      els.stKatex.textContent = katexReady ? "KATEX ACTIVE" : "TEXT FALLBACK";
      els.stKatex.className = "st-val " + (katexReady ? "st-ok" : "st-warn");

      els.sysStatusBadge.textContent = connected && hasModel ? "NOMINAL" : "DEGRADED";
      els.sysStatusBadge.className = "badge " + (connected && hasModel ? "badge-green" : "badge-amber");

      addLog("BOOT", `Status synced: Ollama=${connected}, Model=${data.gemma_model}, Params=${q.param_count}`);
    } catch (err) {
      addLog("ERR", `Status check failed: ${err}`, "err");
    }
  }

  function handleUserSubmit() {
    const raw = els.chatInput.value.trim();
    if (!raw || state.busy) return;
    els.chatInput.value = "";

    if (raw.toLowerCase().startsWith("/solve ")) {
      const rest = raw.slice(7).trim();
      const parts = rest.split("|");
      const expr = parts[0].trim();
      const vars = parts[1]
        ? parts[1].split(",").map((s) => s.trim()).filter(Boolean)
        : ["x"];
      runDirectSolve(expr, vars);
      return;
    }

    runChatStream(raw);
  }

  // Event bindings
  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    handleUserSubmit();
  });

  els.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleUserSubmit();
    }
  });

  els.btnDirectSolve.addEventListener("click", () => {
    const raw = els.chatInput.value.trim();
    if (!raw || state.busy) return;
    els.chatInput.value = "";
    const parts = raw.replace(/^\/solve\s+/i, "").split("|");
    const expr = parts[0].trim();
    const vars = parts[1]
      ? parts[1].split(",").map((s) => s.trim()).filter(Boolean)
      : ["x"];
    runDirectSolve(expr, vars);
  });

  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.busy) return;
      if (btn.dataset.solve) {
        const vars = (btn.dataset.vars || "x").split(",").map((s) => s.trim()).filter(Boolean);
        runDirectSolve(btn.dataset.solve, vars);
      } else if (btn.dataset.prompt) {
        runChatStream(btn.dataset.prompt);
      }
    });
  });

  els.btnScanlines.addEventListener("click", () => {
    const on = document.body.classList.toggle("scanlines-on");
    els.btnScanlines.textContent = on ? "CRT: ON" : "CRT: OFF";
  });

  els.btnCopyLatex.addEventListener("click", async () => {
    if (!state.lastLatex) return;
    try {
      await navigator.clipboard.writeText(state.lastLatex);
      els.btnCopyLatex.textContent = "COPIED";
      setTimeout(() => { els.btnCopyLatex.textContent = "COPY LATEX"; }, 1200);
    } catch (_) {
      addLog("WARN", "Clipboard write denied by browser", "warn");
    }
  });

  els.btnReset.addEventListener("click", () => {
    if (state.busy) return;
    state.history = [];
    state.lastLatex = "";
    state.thinkingChars = 0;
    els.chatTranscript.innerHTML = "";
    appendChatMessage("system", "SYS>", "SESSION RESET. AWAITING NEW INSTRUCTION.", "msg-system");
    els.thinkingStream.innerHTML = `<div class="dim">SESSION RESET.</div>`;
    els.thinkingMetaPill.textContent = "0 CHARS";
    addLog("SYS", "Session history cleared");
  });

  buildSegmentMeter(0);
  refreshStatus();
})();
