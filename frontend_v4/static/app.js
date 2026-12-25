(() => {
  const stage = document.getElementById("stage");
  const chatScroll = document.getElementById("chat-scroll");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const btnSend = document.getElementById("btn-send");
  const btnNewChat = document.getElementById("btn-new-chat");
  const statusDot = document.getElementById("status-dot");
  const statusText = document.getElementById("status-text");
  const activeCartPill = document.getElementById("active-cart-pill");
  const modelPill = document.getElementById("model-pill");
  const cartridgeList = document.getElementById("cartridge-list");
  const hwPanel = document.getElementById("hw-panel");
  const hwBoard = document.getElementById("hw-board");
  const hwTurn = document.getElementById("hw-turn");
  const hwPins = document.getElementById("hw-pins");
  const hwLibs = document.getElementById("hw-libs");
  const hwCompileBadge = document.getElementById("hw-compile-badge");
  const hwCompileToggle = document.getElementById("hw-compile-toggle");
  const btnHwReset = document.getElementById("btn-hw-reset");

  const modals = {
    cartridges: document.getElementById("modal-cartridges"),
    commands: document.getElementById("modal-commands"),
    help: document.getElementById("modal-help"),
  };

  let busy = false;
  let activeCartridge = "python_core";
  let cartridges = [];
  let sessionId = (() => {
    try {
      const existing = sessionStorage.getItem("quintessa_session_id");
      if (existing) return existing;
      const created = "sess_" + Math.random().toString(36).slice(2, 10);
      sessionStorage.setItem("quintessa_session_id", created);
      return created;
    } catch {
      return "default";
    }
  })();

  function renderProjectState(ps) {
    if (!hwPanel || !ps) return;
    const turn = Number(ps.turn || 0);
    const pins = ps.occupied_pins || {};
    const libs = ps.includes || [];
    const pinEntries = Object.entries(pins);
    if (turn === 0 && pinEntries.length === 0 && libs.length === 0) {
      hwPanel.hidden = true;
      return;
    }
    hwPanel.hidden = false;
    hwBoard.textContent = ps.board || "arduino:avr:uno";
    hwTurn.textContent = `Turn ${turn}`;
    hwPins.innerHTML = pinEntries.length
      ? pinEntries
          .map(([p, r]) => `<span class="badge">${escapeHtml(p)} &rarr; ${escapeHtml(r)}</span>`)
          .join(" ")
      : "Pins: none";
    hwLibs.textContent = libs.length ? `Libs: ${libs.join(", ")}` : "Libs: none";
    if (ps.compiled === true) {
      hwCompileBadge.hidden = false;
      hwCompileBadge.className = "badge badge-ok";
      hwCompileBadge.textContent = "VERIFIED";
    } else if (ps.compiled === false) {
      hwCompileBadge.hidden = false;
      hwCompileBadge.className = "badge badge-fail";
      hwCompileBadge.textContent = "FAIL";
    } else if (hwCompileToggle && hwCompileToggle.checked) {
      hwCompileBadge.hidden = false;
      hwCompileBadge.className = "badge badge-stat";
      hwCompileBadge.textContent = "SKIPPED (no arduino-cli)";
    } else {
      hwCompileBadge.hidden = true;
    }
  }

  async function resetHardwareProject() {
    try {
      const resp = await fetch("/api/session/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId }),
      });
      if (resp.ok) {
        const data = await resp.json();
        renderProjectState(data.project_state);
        setStatus("Hardware project session reset.");
      }
    } catch {
      setStatus("Failed to reset project session.", "err");
    }
  }

  function setStatus(text, kind = "ready") {
    statusText.textContent = text;
    statusDot.className = "status-dot" + (kind === "busy" ? " busy" : kind === "err" ? " err" : "");
  }

  function enterChatMode() {
    if (stage.classList.contains("mode-hero")) {
      stage.classList.remove("mode-hero");
      stage.classList.add("mode-chat");
      chatScroll.hidden = false;
      btnNewChat.hidden = false;
    }
  }

  function resetToHero() {
    chatScroll.innerHTML = "";
    chatScroll.hidden = true;
    btnNewChat.hidden = true;
    stage.classList.remove("mode-chat");
    stage.classList.add("mode-hero");
    setStatus("Quintessa is ready.");
    chatInput.focus();
  }

  function scrollToBottom() {
    chatScroll.scrollTop = chatScroll.scrollHeight;
  }

  function openModal(name) {
    closeModals();
    const m = modals[name];
    if (m) m.hidden = false;
  }

  function closeModals() {
    Object.values(modals).forEach((m) => (m.hidden = true));
  }

  async function refreshStatus() {
    try {
      const resp = await fetch("/api/status");
      if (!resp.ok) return;
      const data = await resp.json();
      activeCartridge = data.active_cartridge || activeCartridge;
      cartridges = data.cartridges || [];
      activeCartPill.textContent = activeCartridge;
      if (data.model) modelPill.textContent = data.model;
      renderCartridges();
      if (data.ollama && !data.ollama.connected) {
        setStatus("Ollama is offline — start Ollama to chat.", "err");
      } else if (data.ollama && !data.ollama.model_available) {
        setStatus(`Model ${data.model} not found in Ollama.`, "err");
      } else {
        setStatus("Quintessa is ready.");
      }
    } catch {
      setStatus("Could not reach Quintessa server.", "err");
    }
  }

  function renderCartridges() {
    cartridgeList.innerHTML = "";
    cartridges.forEach((c) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cart-item" + (c.name === activeCartridge ? " active" : "");
      btn.innerHTML = `
        <div>
          <div><strong>${escapeHtml(c.name)}</strong> <span style="color:var(--text-dim)">v${escapeHtml(c.version)}</span></div>
          <div class="cart-desc">${escapeHtml(c.description)}</div>
        </div>
        <div class="badge">${c.vocab_size}v / ${c.num_rules}r</div>
      `;
      btn.addEventListener("click", () => manualSwap(c.name));
      cartridgeList.appendChild(btn);
    });
  }

  async function manualSwap(name) {
    closeModals();
    setStatus(`Hot-swapping to ${name}...`, "busy");
    try {
      const resp = await fetch("/api/swap", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cartridge: name }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Swap failed");
      activeCartridge = data.cartridge;
      activeCartPill.textContent = activeCartridge;
      renderCartridges();
      setStatus(`Swapped to ${data.cartridge} in ${data.swap_ms} ms.`);
    } catch (err) {
      setStatus(err.message, "err");
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;");
  }

  function createAssistantBlock() {
    const wrap = document.createElement("div");
    wrap.className = "msg msg-assistant";

    const meta = document.createElement("div");
    meta.className = "msg-meta-row";
    meta.innerHTML = `
      <img class="avatar-mini" src="/static/mascot.jpg" alt="" onerror="this.style.display='none'" />
      <span class="meta-brand">QUINTESSA</span>
      <span class="meta-time">${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span>
    `;
    wrap.appendChild(meta);

    // Collapsible exposed LLM thinking drawer
    const thinkCard = document.createElement("details");
    thinkCard.className = "think-card is-live";
    thinkCard.open = true;
    const summary = document.createElement("summary");
    summary.innerHTML = `
      <span class="think-summary-left">
        <span class="think-pulse"></span>
        <span class="think-label">Thinking&hellip;</span>
      </span>
      <span class="think-meta">0 chars</span>
    `;
    const thinkBody = document.createElement("div");
    thinkBody.className = "think-body";
    const thinkText = document.createElement("div");
    const specPre = document.createElement("pre");
    specPre.className = "think-spec";
    specPre.hidden = true;
    thinkBody.appendChild(thinkText);
    thinkBody.appendChild(specPre);
    thinkCard.appendChild(summary);
    thinkCard.appendChild(thinkBody);
    thinkCard.hidden = true;
    wrap.appendChild(thinkCard);

    const codeSlot = document.createElement("div");
    wrap.appendChild(codeSlot);

    const narration = document.createElement("div");
    narration.className = "narration";
    narration.hidden = true;
    wrap.appendChild(narration);

    const errorSlot = document.createElement("div");
    wrap.appendChild(errorSlot);

    chatScroll.appendChild(wrap);
    scrollToBottom();

    return {
      thinkCard,
      thinkLabel: summary.querySelector(".think-label"),
      thinkMeta: summary.querySelector(".think-meta"),
      thinkText,
      specPre,
      codeSlot,
      narration,
      errorSlot,
    };
  }

  function renderCodeCard(slot, report) {
    const ok = Boolean(report.solved);
    const badges = [
      `<span class="badge">${escapeHtml(report.cartridge)}</span>`,
      `<span class="badge ${ok ? "badge-ok" : "badge-fail"}">${ok ? "PASSED" : "FAILED"} ${report.passed}/${report.total}</span>`,
      `<span class="badge badge-stat">swap ${report.swap_ms} ms</span>`,
      `<span class="badge badge-stat">${report.simulations} sims</span>`,
      `<span class="badge badge-stat">${report.latency_ms} ms</span>`,
    ];
    if (report.t_states) {
      badges.push(`<span class="badge badge-stat">${escapeHtml(report.t_states)}</span>`);
    }

    const codeText = report.code || report.error || "No verified program found.";
    slot.innerHTML = `
      <div class="code-card">
        <div class="code-head">
          <div class="code-badges">${badges.join("")}</div>
          <button class="copy-btn" type="button">Copy</button>
        </div>
        <pre class="code-pre"><code>${escapeHtml(codeText)}</code></pre>
      </div>
    `;
    const copyBtn = slot.querySelector(".copy-btn");
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(codeText);
        copyBtn.textContent = "Copied!";
        setTimeout(() => (copyBtn.textContent = "Copy"), 1200);
      } catch {
        copyBtn.textContent = "Failed";
      }
    });
  }

  async function sendPrompt(promptText) {
    const text = promptText.trim();
    if (!text || busy) return;

    busy = true;
    btnSend.disabled = true;
    enterChatMode();

    const userMsg = document.createElement("div");
    userMsg.className = "msg msg-user";
    userMsg.textContent = text;
    chatScroll.appendChild(userMsg);
    scrollToBottom();

    const ui = createAssistantBlock();
    let thinkingChars = 0;
    let lastPass = 0;
    setStatus("Gemma 4 is thinking...", "busy");

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          session_id: sessionId,
          compile_check: Boolean(hwCompileToggle && hwCompileToggle.checked),
        }),
      });
      if (!resp.ok || !resp.body) {
        throw new Error(`Server returned HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop() || "";

        for (const chunk of parts) {
          const line = chunk.trim();
          if (!line.startsWith("data:")) continue;
          const ev = JSON.parse(line.slice(5).trim());

          if (ev.type === "status") {
            setStatus(ev.text, "busy");
          } else if (ev.type === "thinking") {
            ui.thinkCard.hidden = false;
            if (ev.pass !== lastPass) {
              if (lastPass !== 0) ui.thinkText.textContent += "\n\n";
              ui.thinkText.textContent += `[Pass ${ev.pass}]\n`;
              lastPass = ev.pass;
            }
            ui.thinkText.textContent += ev.delta;
            thinkingChars += ev.delta.length;
            ui.thinkMeta.textContent = `${thinkingChars} chars`;
            scrollToBottom();
          } else if (ev.type === "spec") {
            ui.thinkCard.hidden = false;
            ui.specPre.hidden = false;
            ui.specPre.textContent = JSON.stringify(ev.spec, null, 2);
            scrollToBottom();
          } else if (ev.type === "swap") {
            activeCartridge = ev.cartridge;
            activeCartPill.textContent = activeCartridge;
            renderCartridges();
          } else if (ev.type === "project_state") {
            renderProjectState(ev.project_state);
          } else if (ev.type === "result") {
            renderCodeCard(ui.codeSlot, ev.report);
            if (ev.report.project_state) {
              renderProjectState(ev.report.project_state);
            }
            scrollToBottom();
          } else if (ev.type === "content") {
            ui.narration.hidden = false;
            ui.narration.textContent += ev.delta;
            scrollToBottom();
          } else if (ev.type === "error") {
            ui.errorSlot.innerHTML = `<div class="error-box">${escapeHtml(ev.error)}</div>`;
            setStatus(ev.error, "err");
            scrollToBottom();
          } else if (ev.type === "done") {
            ui.thinkCard.classList.remove("is-live");
            ui.thinkLabel.textContent = thinkingChars > 0 ? "Thought process" : "Extracted spec";
            if (!ev.error && !ui.errorSlot.innerHTML) {
              setStatus(
                ev.elapsed_ms ? `Quintessa is ready. (${(ev.elapsed_ms / 1000).toFixed(2)}s)` : "Quintessa is ready."
              );
            }
            if (thinkingChars > 0 && ui.codeSlot.innerHTML) {
              ui.thinkCard.open = false;
            }
          }
        }
      }
    } catch (err) {
      ui.thinkCard.classList.remove("is-live");
      ui.errorSlot.innerHTML = `<div class="error-box">${escapeHtml(err.message)}</div>`;
      setStatus(err.message, "err");
    } finally {
      busy = false;
      btnSend.disabled = false;
      chatInput.focus();
    }
  }

  // Composer submit
  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const val = chatInput.value;
    chatInput.value = "";
    chatInput.style.height = "auto";
    sendPrompt(val);
  });

  chatInput.addEventListener("input", () => {
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + "px";
  });

  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      chatForm.requestSubmit();
    }
  });

  // Global keyboard shortcuts matching mockup pills
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeModals();
      return;
    }
    if (e.key === "Tab" && !e.shiftKey && !e.ctrlKey && !e.altKey) {
      e.preventDefault();
      openModal("cartridges");
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "p") {
      e.preventDefault();
      openModal("commands");
      return;
    }
    if (e.key === "/" && document.activeElement !== chatInput) {
      e.preventDefault();
      openModal("help");
    } else if (e.key === "/" && chatInput.value === "" && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      openModal("help");
    }
  });

  document.querySelectorAll(".shortcut-btn").forEach((btn) => {
    btn.addEventListener("click", () => openModal(btn.dataset.action));
  });

  document.querySelectorAll("[data-close]").forEach((btn) => {
    btn.addEventListener("click", closeModals);
  });

  document.querySelectorAll(".modal-backdrop").forEach((bd) => {
    bd.addEventListener("click", (e) => {
      if (e.target === bd) closeModals();
    });
  });

  document.querySelectorAll(".cmd-item[data-prompt]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.prompt;
      closeModals();
      sendPrompt(p);
    });
  });

  document.getElementById("cmd-clear-chat").addEventListener("click", () => {
    closeModals();
    resetToHero();
  });

  if (btnHwReset) {
    btnHwReset.addEventListener("click", resetHardwareProject);
  }
  btnNewChat.addEventListener("click", resetToHero);

  refreshStatus();
  fetch(`/api/session/${encodeURIComponent(sessionId)}`)
    .then((r) => (r.ok ? r.json() : null))
    .then((d) => {
      if (d && d.project_state) renderProjectState(d.project_state);
    })
    .catch(() => {});
  chatInput.focus();
})();
