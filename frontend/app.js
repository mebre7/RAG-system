const API_URL = "http://127.0.0.1:8000";
const form = document.querySelector("#chat-form");
const input = document.querySelector("#question");
const conversation = document.querySelector("#conversation");
const intro = document.querySelector("#intro");
const submitButton = form.querySelector("button[type=submit]");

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
  label.textContent = "FROM YOUR BOOK";
  const answer = document.createElement("div");
  answer.textContent = data.answer;
  body.append(label, answer);
  block.append(icon, body);
  item.append(block);

  if (data.sources?.length) {
    const details = document.createElement("details");
    details.className = "sources";
    const summary = document.createElement("summary");
    summary.textContent = `Sources · ${data.sources.length} passages`;
    details.append(summary);
    for (const source of data.sources) {
      const excerpt = document.createElement("div");
      excerpt.className = "source";
      const page = document.createElement("strong");
      page.textContent = source.page ? `Page ${source.page} — ` : "Book passage — ";
      excerpt.append(page, document.createTextNode(source.excerpt));
      details.append(excerpt);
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
  loading.textContent = "Looking through the book…";
  item.append(loading);
  conversation.scrollTop = conversation.scrollHeight;

  try {
    const response = await fetch(`${API_URL}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: cleanQuestion }),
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
