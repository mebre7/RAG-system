const API_URL = "http://127.0.0.1:8000";
const MODE_STORAGE_KEY = "fieldnotes.ragMode";

const MODE_COPY = {
  simple: {
    sidebarNote:
      "Simple RAG retrieves the closest passages from your book and answers directly from them.",
    composerHint: "Simple RAG · Grounded in the book",
    placeholder: "Ask anything about this book…",
    loading: "Looking through the book…",
  },
  crag: {
    sidebarNote:
      "Corrective RAG evaluates retrieved book chunks, rewrites queries for web search if needed, and filters sentences before answering.",
    composerHint: "Corrective RAG · Book evaluation + web fallback",
    placeholder: "Ask about the book or a broader/recent topic…",
    loading: "Evaluating book chunks & web sources…",
  },
};

const form = document.querySelector("#chat-form");
const input = document.querySelector("#question");
const conversation = document.querySelector("#conversation");
const intro = document.querySelector("#intro");
const submitButton = form.querySelector("button[type=submit]");
const sidebarModeNote = document.querySelector("#sidebar-mode-note");
const composerModeHint = document.querySelector("#composer-mode-hint");
const modeControls = document.querySelectorAll("[data-mode]");

let selectedMode = readSavedMode();

function readSavedMode() {
  try {
    const saved = window.localStorage.getItem(MODE_STORAGE_KEY);
    return saved === "crag" ? "crag" : "simple";
  } catch {
    return "simple";
  }
}

function setMode(mode) {
  selectedMode = mode === "crag" ? "crag" : "simple";
  try {
    window.localStorage.setItem(MODE_STORAGE_KEY, selectedMode);
  } catch {
    // Ignore storage errors in restricted browsing contexts.
  }

  for (const control of modeControls) {
    const active = control.dataset.mode === selectedMode;
    control.classList.toggle("is-active", active);
    control.setAttribute("aria-pressed", String(active));
  }

  const copy = MODE_COPY[selectedMode];
  if (sidebarModeNote) sidebarModeNote.textContent = copy.sidebarNote;
  if (composerModeHint) composerModeHint.textContent = copy.composerHint;
  if (input) input.placeholder = copy.placeholder;
}

function isSafeHttpUrl(url) {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

function addQuestion(text) {
  const item = document.createElement("div");
  item.className = "message";
  const bubble = document.createElement("div");
  bubble.className = "question-bubble";
  bubble.textContent = text;
  item.append(bubble);
  conversation.append(item);
  return item;
}

function buildSourceElement(source) {
  const excerpt = document.createElement("div");
  excerpt.className = "source";

  if (source.kind === "web") {
    const prefix = document.createElement("strong");
    prefix.textContent = "Web — ";
    excerpt.append(prefix);

    if (source.url && isSafeHttpUrl(source.url)) {
      const link = document.createElement("a");
      link.className = "source-link";
      link.href = source.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = source.title || source.url;
      excerpt.append(link, document.createTextNode(": "));
    } else if (source.title) {
      const title = document.createElement("strong");
      title.textContent = `${source.title}: `;
      excerpt.append(title);
    }

    excerpt.append(document.createTextNode(source.excerpt));
    return excerpt;
  }

  const page = document.createElement("strong");
  page.textContent = source.page ? `Page ${source.page} — ` : "Book passage — ";
  excerpt.append(page, document.createTextNode(source.excerpt));
  return excerpt;
}

function addAnswer(item, data) {
  const block = document.createElement("div");
  block.className = "answer-block";
  const icon = document.createElement("div");
  icon.className = "answer-icon";
  icon.textContent = "f";
  const body = document.createElement("div");
  body.className = "answer-content";

  const label = document.createElement("div");
  label.className = "answer-label";
  const modeLabel = data.mode === "crag" ? "CORRECTIVE RAG" : "SIMPLE RAG · FROM YOUR BOOK";
  label.append(document.createTextNode(modeLabel));

  if (data.mode === "crag" && data.verdict) {
    const badge = document.createElement("span");
    const verdictSlug = data.verdict.toLowerCase();
    badge.className = `verdict-badge verdict-${verdictSlug}`;
    badge.textContent = data.verdict;
    label.append(badge);
  }

  body.append(label);

  if (data.mode === "crag" && (data.web_query || data.reason)) {
    const meta = document.createElement("div");
    meta.className = "crag-meta";
    if (data.reason) {
      meta.append(document.createTextNode(data.reason));
    }
    if (data.web_query) {
      if (data.reason) meta.append(document.createTextNode(" · "));
      meta.append(document.createTextNode("Web query: "));
      const code = document.createElement("code");
      code.textContent = data.web_query;
      meta.append(code);
    }
    body.append(meta);
  }

  const answer = document.createElement("div");
  answer.textContent = data.answer;
  body.append(answer);
  block.append(icon, body);
  item.append(block);

  if (data.sources?.length) {
    const details = document.createElement("details");
    details.className = "sources";
    const summary = document.createElement("summary");
    summary.textContent = `Sources · ${data.sources.length} ${data.sources.length === 1 ? "source" : "sources"}`;
    details.append(summary);
    for (const source of data.sources) {
      details.append(buildSourceElement(source));
    }
    item.append(details);
  }
}

async function ask(question) {
  const cleanQuestion = question.trim();
  if (!cleanQuestion) return;
  intro.hidden = true;
  input.value = "";
  input.style.height = "auto";
  submitButton.disabled = true;
  const item = addQuestion(cleanQuestion);
  const loading = document.createElement("div");
  loading.className = "typing";
  loading.textContent = MODE_COPY[selectedMode].loading;
  item.append(loading);
  conversation.scrollTop = conversation.scrollHeight;

  try {
    const response = await fetch(`${API_URL}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: cleanQuestion, mode: selectedMode }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
    loading.remove();
    addAnswer(item, data);
  } catch (error) {
    loading.remove();
    const message = document.createElement("p");
    message.className = "error";
    message.textContent = `${error.message}. Is the FastAPI server running at ${API_URL}?`;
    item.append(message);
  } finally {
    submitButton.disabled = false;
    input.focus();
    conversation.scrollTop = conversation.scrollHeight;
  }
}

setMode(selectedMode);

for (const control of modeControls) {
  control.addEventListener("click", () => setMode(control.dataset.mode));
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  ask(input.value);
});
input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
});
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});
document.querySelectorAll("[data-question]").forEach((button) => {
  button.addEventListener("click", () => ask(button.dataset.question));
});
