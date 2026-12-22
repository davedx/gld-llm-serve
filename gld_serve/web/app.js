/* Casimir Lab chat.casimirlab.nl client — zero dependencies, localStorage history, live SSE streaming. */

const STORAGE_KEY = "casimir_chat_v1";
const SETTINGS_KEY = "casimir_chat_settings_v1";
const THEME_KEY = "casimir_chat_theme_v1";

const DEFAULT_SETTINGS = {
  systemPrompt: "",
  temperature: 0.6,
  topP: 0.9,
  repetitionPenalty: 1.1,
  maxTokens: 768,
};

// ---------------- State ----------------
let chats = loadChats();
let settings = loadSettings();
let activeChatId = chats.length ? chats[0].id : null;
let activeModel = "gld-llm";
let abortController = null;
let isGenerating = false;

// ---------------- DOM ----------------
const appEl = document.getElementById("app");
const backdropEl = document.getElementById("backdrop");
const chatListEl = document.getElementById("chat-list");
const newChatBtn = document.getElementById("new-chat-btn");
const clearAllBtn = document.getElementById("clear-all-btn");
const sidebarToggleBtn = document.getElementById("sidebar-toggle");
const statusDotEl = document.getElementById("status-dot");
const modelNameEl = document.getElementById("model-name");
const settingsBtn = document.getElementById("settings-btn");
const settingsPopover = document.getElementById("settings-popover");
const settingSystemEl = document.getElementById("setting-system");
const settingTempEl = document.getElementById("setting-temp");
const settingTempValEl = document.getElementById("setting-temp-val");
const settingTopPEl = document.getElementById("setting-topp");
const settingTopPValEl = document.getElementById("setting-topp-val");
const settingRepEl = document.getElementById("setting-rep");
const settingRepValEl = document.getElementById("setting-rep-val");
const settingMaxTokEl = document.getElementById("setting-maxtok");
const settingMaxTokValEl = document.getElementById("setting-maxtok-val");
const settingsResetBtn = document.getElementById("settings-reset");
const themeToggleBtn = document.getElementById("theme-toggle");
const messagesScrollEl = document.getElementById("messages-scroll");
const emptyStateEl = document.getElementById("empty-state");
const messagesEl = document.getElementById("messages");
const errorBannerEl = document.getElementById("error-banner");
const errorTextEl = document.getElementById("error-text");
const errorCloseBtn = document.getElementById("error-close");
const composerForm = document.getElementById("composer-form");
const promptInput = document.getElementById("prompt-input");
const sendBtn = document.getElementById("send-btn");
const stopBtn = document.getElementById("stop-btn");

// ---------------- Persistence ----------------
function loadChats() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveChats() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(chats));
  } catch {
    showError("Browser storage is full; older chats may not be saved.");
  }
}

function loadSettings() {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    return { ...DEFAULT_SETTINGS, ...(raw ? JSON.parse(raw) : {}) };
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

function saveSettings() {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // ignore storage quota errors on tiny settings payload
  }
}

function initTheme() {
  const saved = localStorage.getItem(THEME_KEY);
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const theme = saved || (prefersDark ? "dark" : "light");
  document.documentElement.dataset.theme = theme;
}

function toggleTheme() {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem(THEME_KEY, next);
}

// ---------------- Helpers ----------------
function genId() {
  return "c_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 8);
}

function getActiveChat() {
  return chats.find((c) => c.id === activeChatId) || null;
}

function deriveTitle(text) {
  const clean = text.replace(/\s+/g, " ").trim();
  return clean.length > 44 ? clean.slice(0, 44) + "…" : clean || "New chat";
}

function showError(msg) {
  errorTextEl.textContent = msg;
  errorBannerEl.hidden = false;
}

function hideError() {
  errorBannerEl.hidden = true;
  errorTextEl.textContent = "";
}

function escapeHtml(s) {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatInline(escaped) {
  // Inline code first so markdown symbols inside code aren't formatted
  const codeSpans = [];
  let s = escaped.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = codeSpans.length;
    codeSpans.push(`<code>${code}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });
  s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  return s.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeSpans[Number(idx)]);
}

function renderMarkdown(rawText) {
  if (!rawText) return "";

  // Extract optional <|think|>...<|/think|> reasoning block cleanly
  let thinkHtml = "";
  let bodyText = rawText;
  const thinkStart = bodyText.indexOf("<|think|>");
  if (thinkStart !== -1) {
    const thinkEnd = bodyText.indexOf("<|/think|>", thinkStart + 9);
    if (thinkEnd !== -1) {
      const thought = bodyText.slice(thinkStart + 9, thinkEnd).trim();
      thinkHtml = `<details class="think-box"><summary>Thought process</summary><div class="think-content">${escapeHtml(thought)}</div></details>`;
      bodyText = (bodyText.slice(0, thinkStart) + bodyText.slice(thinkEnd + 10)).trim();
    } else {
      const thought = bodyText.slice(thinkStart + 9).trim();
      thinkHtml = `<details class="think-box" open><summary>Thinking…</summary><div class="think-content">${escapeHtml(thought)}</div></details>`;
      bodyText = bodyText.slice(0, thinkStart).trim();
    }
  }

  // Split by fenced code blocks ```lang\n...\n```
  const segments = [];
  const fenceRe = /```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g;
  let last = 0;
  let m;
  while ((m = fenceRe.exec(bodyText)) !== null) {
    if (m.index > last) segments.push({ type: "text", content: bodyText.slice(last, m.index) });
    segments.push({ type: "code", lang: m[1] || "code", content: m[2].replace(/\n$/, "") });
    last = fenceRe.lastIndex;
  }
  if (last < bodyText.length) {
    const tail = bodyText.slice(last);
    // Handle an unclosed code fence gracefully while streaming
    const openFence = tail.match(/```([a-zA-Z0-9_+-]*)\n([\s\S]*)$/);
    if (openFence) {
      const before = tail.slice(0, openFence.index);
      if (before) segments.push({ type: "text", content: before });
      segments.push({ type: "code", lang: openFence[1] || "code", content: openFence[2] });
    } else {
      segments.push({ type: "text", content: tail });
    }
  }

  const htmlParts = [];
  if (thinkHtml) htmlParts.push(thinkHtml);

  for (const seg of segments) {
    if (seg.type === "code") {
      const lang = escapeHtml(seg.lang);
      const code = escapeHtml(seg.content);
      htmlParts.push(
        `<div class="code-block"><div class="code-head"><span>${lang}</span><button class="code-copy" type="button">Copy</button></div><pre><code>${code}</code></pre></div>`
      );
      continue;
    }

    const lines = seg.content.split("\n");
    let para = [];
    let listType = null;
    let listItems = [];

    const flushPara = () => {
      if (!para.length) return;
      htmlParts.push(`<p>${para.map((l) => formatInline(escapeHtml(l))).join("<br>")}</p>`);
      para = [];
    };
    const flushList = () => {
      if (!listType) return;
      htmlParts.push(`<${listType}>${listItems.map((i) => `<li>${formatInline(escapeHtml(i))}</li>`).join("")}</${listType}>`);
      listType = null;
      listItems = [];
    };

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        flushPara();
        flushList();
        continue;
      }
      const hMatch = trimmed.match(/^(#{1,3})\s+(.*)$/);
      if (hMatch) {
        flushPara();
        flushList();
        const lvl = hMatch[1].length;
        htmlParts.push(`<h${lvl}>${formatInline(escapeHtml(hMatch[2]))}</h${lvl}>`);
        continue;
      }
      const bqMatch = trimmed.match(/^>\s?(.*)$/);
      if (bqMatch) {
        flushPara();
        flushList();
        htmlParts.push(`<blockquote>${formatInline(escapeHtml(bqMatch[1]))}</blockquote>`);
        continue;
      }
      const ulMatch = trimmed.match(/^[-*]\s+(.*)$/);
      if (ulMatch) {
        flushPara();
        if (listType && listType !== "ul") flushList();
        listType = "ul";
        listItems.push(ulMatch[1]);
        continue;
      }
      const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
      if (olMatch) {
        flushPara();
        if (listType && listType !== "ol") flushList();
        listType = "ol";
        listItems.push(olMatch[1]);
        continue;
      }
      flushList();
      para.push(line);
    }
    flushPara();
    flushList();
  }

  return htmlParts.join("");
}

// ---------------- Rendering ----------------
function renderSidebar() {
  chatListEl.innerHTML = "";
  if (!chats.length) {
    const empty = document.createElement("div");
    empty.className = "chat-list-empty";
    empty.textContent = "No saved chats yet.";
    chatListEl.appendChild(empty);
    return;
  }

  for (const chat of chats) {
    const item = document.createElement("div");
    item.className = "chat-item" + (chat.id === activeChatId ? " active" : "");
    item.dataset.id = chat.id;

    const title = document.createElement("span");
    title.className = "chat-item-title";
    title.textContent = chat.title || "New chat";
    item.appendChild(title);

    const del = document.createElement("button");
    del.className = "chat-item-del";
    del.type = "button";
    del.title = "Delete chat";
    del.setAttribute("aria-label", "Delete chat");
    del.textContent = "×";
    del.addEventListener("click", (e) => {
      e.stopPropagation();
      deleteChat(chat.id);
    });
    item.appendChild(del);

    item.addEventListener("click", () => {
      if (isGenerating) stopGeneration();
      activeChatId = chat.id;
      closeMobileSidebar();
      renderSidebar();
      renderMessages();
      promptInput.focus();
    });
    chatListEl.appendChild(item);
  }
}

function attachCodeCopyHandlers(container) {
  for (const btn of container.querySelectorAll(".code-copy")) {
    btn.addEventListener("click", async () => {
      const codeEl = btn.closest(".code-block")?.querySelector("code");
      if (!codeEl) return;
      try {
        await navigator.clipboard.writeText(codeEl.textContent || "");
        btn.textContent = "Copied";
        setTimeout(() => { btn.textContent = "Copy"; }, 1400);
      } catch {
        btn.textContent = "Failed";
      }
    });
  }
}

function renderMessages() {
  const chat = getActiveChat();
  messagesEl.innerHTML = "";
  if (!chat || !chat.messages.length) {
    emptyStateEl.hidden = false;
    return;
  }
  emptyStateEl.hidden = true;

  chat.messages.forEach((msg, idx) => {
    const row = document.createElement("div");
    row.className = `msg msg-${msg.role}`;
    row.dataset.index = String(idx);

    if (msg.role === "user") {
      const bubble = document.createElement("div");
      bubble.className = "msg-bubble";
      bubble.textContent = msg.content;
      row.appendChild(bubble);
    } else {
      const role = document.createElement("div");
      role.className = "msg-role";
      role.textContent = activeModel;
      row.appendChild(role);

      const body = document.createElement("div");
      body.className = "msg-body" + (msg.streaming ? " streaming-cursor" : "");
      body.innerHTML = renderMarkdown(msg.content);
      attachCodeCopyHandlers(body);
      row.appendChild(body);

      if (!msg.streaming && msg.content) {
        const actions = document.createElement("div");
        actions.className = "msg-actions";

        const copyBtn = document.createElement("button");
        copyBtn.className = "msg-action-btn";
        copyBtn.type = "button";
        copyBtn.textContent = "Copy";
        copyBtn.addEventListener("click", async () => {
          try {
            await navigator.clipboard.writeText(msg.content);
            copyBtn.textContent = "Copied";
            setTimeout(() => { copyBtn.textContent = "Copy"; }, 1400);
          } catch {
            // ignore clipboard errors
          }
        });
        actions.appendChild(copyBtn);

        if (idx === chat.messages.length - 1) {
          const regenBtn = document.createElement("button");
          regenBtn.className = "msg-action-btn";
          regenBtn.type = "button";
          regenBtn.textContent = "Regenerate";
          regenBtn.addEventListener("click", () => regenerateLast());
          actions.appendChild(regenBtn);
        }
        row.appendChild(actions);
      }
    }
    messagesEl.appendChild(row);
  });

  scrollToBottom();
}

function scrollToBottom() {
  messagesScrollEl.scrollTop = messagesScrollEl.scrollHeight;
}

function updateComposerControls() {
  const hasText = promptInput.value.trim().length > 0;
  sendBtn.hidden = isGenerating;
  stopBtn.hidden = !isGenerating;
  sendBtn.disabled = isGenerating || !hasText;
}

function autoResizeInput() {
  promptInput.style.height = "auto";
  promptInput.style.height = Math.min(promptInput.scrollHeight, 200) + "px";
  updateComposerControls();
}

// ---------------- Chat lifecycle ----------------
function startNewChat() {
  if (isGenerating) stopGeneration();
  activeChatId = null;
  hideError();
  closeMobileSidebar();
  renderSidebar();
  renderMessages();
  promptInput.focus();
}

function deleteChat(id) {
  if (isGenerating && id === activeChatId) stopGeneration();
  chats = chats.filter((c) => c.id !== id);
  if (activeChatId === id) {
    activeChatId = chats.length ? chats[0].id : null;
  }
  saveChats();
  renderSidebar();
  renderMessages();
}

function clearAllChats() {
  if (!chats.length) return;
  if (!window.confirm("Delete all saved chats from this browser?")) return;
  if (isGenerating) stopGeneration();
  chats = [];
  activeChatId = null;
  saveChats();
  renderSidebar();
  renderMessages();
}

function stopGeneration() {
  if (abortController) {
    abortController.abort();
    abortController = null;
  }
}

async function sendMessage(text) {
  const trimmed = text.trim();
  if (!trimmed || isGenerating) return;
  hideError();

  let chat = getActiveChat();
  if (!chat) {
    chat = {
      id: genId(),
      title: deriveTitle(trimmed),
      updatedAt: Date.now(),
      messages: [],
    };
    chats.unshift(chat);
    activeChatId = chat.id;
  } else {
    chat.updatedAt = Date.now();
    chats = [chat, ...chats.filter((c) => c.id !== chat.id)];
  }

  chat.messages.push({ role: "user", content: trimmed });
  saveChats();
  promptInput.value = "";
  autoResizeInput();
  renderSidebar();
  renderMessages();

  await streamAssistantReply(chat);
}

async function regenerateLast() {
  const chat = getActiveChat();
  if (!chat || isGenerating || !chat.messages.length) return;
  if (chat.messages[chat.messages.length - 1].role === "assistant") {
    chat.messages.pop();
  }
  if (!chat.messages.length) return;
  hideError();
  saveChats();
  renderMessages();
  await streamAssistantReply(chat);
}

function stripThinkForHistory(text) {
  if (!text) return "";
  // Remove completed <|think|>...<|/think|> blocks from prior turns (matches DeepSeek-R1/Qwen3 multi-turn practice)
  let cleaned = text.replace(/<\|think\|>[\s\S]*?<\|\/think\|>\s*/g, "");
  // Also drop an unclosed <|think|> tail (e.g. from a truncated/stopped turn) and stray orphan closing tags
  const unclosed = cleaned.indexOf("<|think|>");
  if (unclosed !== -1) cleaned = cleaned.slice(0, unclosed);
  cleaned = cleaned.replace(/<\|\/think\|>\s*/g, "");
  return cleaned.trim();
}

async function streamAssistantReply(chat) {
  const payloadMessages = [];
  if (settings.systemPrompt.trim()) {
    payloadMessages.push({ role: "system", content: settings.systemPrompt.trim() });
  }
  for (const m of chat.messages) {
    const content = m.role === "assistant" ? stripThinkForHistory(m.content) : m.content;
    if (content) {
      payloadMessages.push({ role: m.role, content });
    }
  }

  const assistantMsg = { role: "assistant", content: "", streaming: true };
  chat.messages.push(assistantMsg);
  isGenerating = true;
  abortController = new AbortController();
  updateComposerControls();
  renderMessages();

  const lastBodyEl = () => messagesEl.lastElementChild?.querySelector(".msg-body");

  try {
    const resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: abortController.signal,
      body: JSON.stringify({
        model: activeModel,
        messages: payloadMessages,
        temperature: Number(settings.temperature),
        top_p: Number(settings.topP),
        repetition_penalty: Number(settings.repetitionPenalty),
        max_tokens: Number(settings.maxTokens),
        stream: true,
      }),
    });

    if (!resp.ok) {
      let errMsg = `Server error (${resp.status})`;
      try {
        const j = await resp.json();
        if (j?.error?.message) errMsg = j.error.message;
      } catch {
        // non-JSON error body
      }
      if (resp.status === 429) {
        const retry = resp.headers.get("Retry-After");
        if (retry && !errMsg.includes(retry)) errMsg += ` (retry in ${retry}s)`;
      }
      throw new Error(errMsg);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        for (const line of part.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          const data = line.slice(6).trim();
          if (data === "[DONE]") continue;
          let parsed;
          try {
            parsed = JSON.parse(data);
          } catch {
            continue;
          }
          if (parsed.error?.message) {
            throw new Error(parsed.error.message);
          }
          const delta = parsed.choices?.[0]?.delta?.content;
          if (delta) {
            assistantMsg.content += delta;
            const bodyEl = lastBodyEl();
            if (bodyEl) {
              bodyEl.innerHTML = renderMarkdown(assistantMsg.content);
              scrollToBottom();
            }
          }
        }
      }
    }
  } catch (err) {
    if (err?.name === "AbortError") {
      if (!assistantMsg.content) {
        chat.messages.pop();
      }
    } else {
      if (!assistantMsg.content) {
        chat.messages.pop();
      }
      showError(err?.message || "Could not reach the model server.");
    }
  } finally {
    assistantMsg.streaming = false;
    isGenerating = false;
    abortController = null;
    chat.updatedAt = Date.now();
    saveChats();
    updateComposerControls();
    renderSidebar();
    renderMessages();
  }
}

// ---------------- Model status ----------------
async function fetchModelStatus() {
  try {
    const resp = await fetch("/v1/models");
    if (!resp.ok) throw new Error("status " + resp.status);
    const data = await resp.json();
    const id = data?.data?.[0]?.id;
    if (id) {
      activeModel = id;
      modelNameEl.textContent = id;
    }
    statusDotEl.className = "status-dot online";
  } catch {
    statusDotEl.className = "status-dot offline";
  }
}

// ---------------- UI Events ----------------
function isMobile() {
  return window.innerWidth <= 780;
}

function closeMobileSidebar() {
  appEl.classList.remove("sidebar-open-mobile");
  backdropEl.hidden = true;
}

sidebarToggleBtn.addEventListener("click", () => {
  if (isMobile()) {
    const open = appEl.classList.toggle("sidebar-open-mobile");
    backdropEl.hidden = !open;
  } else {
    appEl.classList.toggle("sidebar-collapsed");
  }
});
backdropEl.addEventListener("click", closeMobileSidebar);

newChatBtn.addEventListener("click", startNewChat);
clearAllBtn.addEventListener("click", clearAllChats);
themeToggleBtn.addEventListener("click", toggleTheme);
errorCloseBtn.addEventListener("click", hideError);
stopBtn.addEventListener("click", stopGeneration);

composerForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sendMessage(promptInput.value);
});

promptInput.addEventListener("input", autoResizeInput);
promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!sendBtn.disabled) sendMessage(promptInput.value);
  }
});

for (const btn of document.querySelectorAll(".starter")) {
  btn.addEventListener("click", () => {
    const p = btn.dataset.prompt;
    if (p) sendMessage(p);
  });
}

// Settings popover
function syncSettingsUI() {
  settingSystemEl.value = settings.systemPrompt;
  settingTempEl.value = String(settings.temperature);
  settingTempValEl.textContent = Number(settings.temperature).toFixed(2).replace(/0$/, "");
  settingTopPEl.value = String(settings.topP);
  settingTopPValEl.textContent = Number(settings.topP).toFixed(2).replace(/0$/, "");
  settingRepEl.value = String(settings.repetitionPenalty);
  settingRepValEl.textContent = Number(settings.repetitionPenalty).toFixed(2).replace(/0$/, "");
  settingMaxTokEl.value = String(settings.maxTokens);
  settingMaxTokValEl.textContent = String(settings.maxTokens);
}

settingsBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  const next = !settingsPopover.hidden;
  settingsPopover.hidden = next;
  settingsBtn.setAttribute("aria-expanded", String(!next));
});

document.addEventListener("click", (e) => {
  if (!settingsPopover.hidden && !settingsPopover.contains(e.target) && e.target !== settingsBtn) {
    settingsPopover.hidden = true;
    settingsBtn.setAttribute("aria-expanded", "false");
  }
});

settingSystemEl.addEventListener("input", () => {
  settings.systemPrompt = settingSystemEl.value;
  saveSettings();
});
settingTempEl.addEventListener("input", () => {
  settings.temperature = Number(settingTempEl.value);
  syncSettingsUI();
  saveSettings();
});
settingTopPEl.addEventListener("input", () => {
  settings.topP = Number(settingTopPEl.value);
  syncSettingsUI();
  saveSettings();
});
settingRepEl.addEventListener("input", () => {
  settings.repetitionPenalty = Number(settingRepEl.value);
  syncSettingsUI();
  saveSettings();
});
settingMaxTokEl.addEventListener("input", () => {
  settings.maxTokens = Number(settingMaxTokEl.value);
  syncSettingsUI();
  saveSettings();
});
settingsResetBtn.addEventListener("click", () => {
  settings = { ...DEFAULT_SETTINGS };
  syncSettingsUI();
  saveSettings();
});

// Keyboard shortcut: Cmd/Ctrl+K for new chat
document.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    startNewChat();
  }
});

// ---------------- Boot ----------------
initTheme();
syncSettingsUI();
renderSidebar();
renderMessages();
updateComposerControls();
fetchModelStatus();
setInterval(fetchModelStatus, 30_000);
