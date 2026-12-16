"use strict";

const state = {
  mode: "explain",
  history: [], // [{role, content}], user turns are the redacted text the model saw
  sessionId: sessionStorage.getItem("learnbot-session") || crypto.randomUUID(),
};
sessionStorage.setItem("learnbot-session", state.sessionId);

const MODE_HINTS = {
  explain: "Explain mode: ask about any topic and get a clear explanation with examples.",
  homework_help: "Homework help: share a problem and get guided step by step. The tutor won't just hand over the answer.",
};

const $ = (id) => document.getElementById(id);
const log = $("log");

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value);
  }
  for (const child of children) if (child) node.append(child);
  return node;
}

// ------------------------------------------------------------------ markdown
// A small, safe renderer for tutor replies: text is HTML-escaped first, then a
// fixed set of tags is added. Links and raw HTML are never rendered.

function escapeHTML(text) {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

function renderInline(escaped) {
  const codes = [];
  let html = escaped.replace(/`([^`\n]+)`/g, (_, code) => `\u0000${codes.push(code) - 1}\u0000`);
  html = html
    .replace(/\*\*(?=\S)([^*\n]+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*\w])\*(?=\S)([^*\n]+?)\*(?!\w)/g, "$1<em>$2</em>")
    .replace(/(^|[^_\w])_(?=\S)([^_\n]+?)_(?!\w)/g, "$1<em>$2</em>");
  return html.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code>${codes[Number(i)]}</code>`);
}

function renderMarkdown(text) {
  const lines = escapeHTML(text.replace(/\r\n?/g, "\n")).split("\n");
  const out = [];
  let paragraph = [];
  let list = null; // {type: "ul" | "ol", items: []}

  const flushParagraph = () => {
    if (paragraph.length) out.push(`<p>${paragraph.map(renderInline).join("<br>")}</p>`);
    paragraph = [];
  };
  const flushList = () => {
    if (list) out.push(`<${list.type}>${list.items.map((i) => `<li>${renderInline(i)}</li>`).join("")}</${list.type}>`);
    list = null;
  };
  const flush = () => { flushParagraph(); flushList(); };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const fence = line.match(/^\s*```/);
    if (fence) {
      flush();
      const code = [];
      while (++i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i]);
      out.push(`<pre><code>${code.join("\n")}</code></pre>`);
      continue;
    }
    const heading = line.match(/^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/);
    const bullet = line.match(/^\s*[-*+]\s+(.*)$/);
    const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
    if (/^\s*$/.test(line)) {
      flush();
    } else if (/^\s{0,3}([-*_])(\s*\1){2,}\s*$/.test(line)) {
      flush();
      out.push("<hr>");
    } else if (heading) {
      flush();
      const level = Math.min(heading[1].length + 2, 6); // # -> h3, so replies never outrank the page title
      out.push(`<h${level}>${renderInline(heading[2])}</h${level}>`);
    } else if (bullet || numbered) {
      flushParagraph();
      const type = bullet ? "ul" : "ol";
      if (list && list.type !== type) flushList();
      list = list || { type, items: [] };
      list.items.push((bullet || numbered)[1]);
    } else if (/^\s*&gt;\s?/.test(line)) {
      flush();
      out.push(`<blockquote>${renderInline(line.replace(/^\s*&gt;\s?/, ""))}</blockquote>`);
    } else if (list && /^\s{2,}\S/.test(line)) {
      list.items[list.items.length - 1] += " " + line.trim(); // wrapped list item
    } else {
      flushList();
      paragraph.push(line);
    }
  }
  flush();
  return out.join("");
}

function inlineMarkdown(tag, className, text) {
  const node = el(tag, { class: className });
  node.innerHTML = renderInline(escapeHTML(text));
  return node;
}

function markdownBubble(text) {
  const bubble = el("div", { class: "bubble md" });
  bubble.innerHTML = renderMarkdown(text); // safe: renderMarkdown escapes all input first
  return bubble;
}

function addMessage(role, text, extraClass = "", markdown = false) {
  const bubble = markdown ? markdownBubble(text) : el("div", { class: "bubble", text });
  const msg = el("div", { class: `msg ${role} ${extraClass}`.trim() }, bubble);
  log.append(msg);
  msg.scrollIntoView({ behavior: "smooth", block: "end" });
  return msg;
}

function reportPanel(report) {
  const total = report.results.reduce((sum, r) => sum + (r.latency_ms || 0), 0);
  const failed = report.results.filter((r) => r.outcome === "fail").length;
  const summary = el("summary", {},
    el("span", { class: `dot ${report.passed ? "ok" : "bad"}` }),
    document.createTextNode(
      `Guard report: ${report.results.length} checks, ${failed} failed` +
      (report.attempts > 1 ? `, ${report.attempts} attempts` : "") + `, ${Math.round(total)} ms`
    ));
  const head = el("tr", {}, ...["Validator", "Stage", "Result", "Action", "Try", "ms", "Detail"].map((h) => el("th", { text: h })));
  const rows = report.results.map((r) => el("tr", {},
    el("td", { text: r.validator }),
    el("td", { text: r.stage }),
    el("td", {}, el("span", { class: `badge ${r.outcome}`, text: r.outcome })),
    el("td", { text: r.action }),
    el("td", { text: r.stage === "input" ? "–" : String(r.attempt + 1) }),
    el("td", { text: String(Math.round(r.latency_ms)) }),
    el("td", { class: "detail", text: r.detail || "" }),
  ));
  return el("details", { class: "report" }, summary, el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows)));
}

async function postJSON(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(typeof data.detail === "string" ? data.detail : `Request failed (${response.status})`);
    error.data = data;
    throw error;
  }
  return data;
}

function setBusy(busy) {
  for (const id of ["send", "quiz-open"]) $(id).disabled = busy;
  document.querySelectorAll("#quiz-form button[type=submit]").forEach((b) => (b.disabled = busy));
}

// ------------------------------------------------------------------ chat

$("composer").addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = $("input");
  const message = input.value.trim();
  if (!message) return;
  input.value = "";
  const userMsg = addMessage("user", message);
  const thinking = addMessage("bot", "Thinking…", "thinking");
  setBusy(true);
  try {
    const data = await postJSON("/chat", {
      session_id: state.sessionId,
      message,
      mode: state.mode,
      history: state.history,
    });
    thinking.remove();
    if (data.redacted_message !== message) {
      userMsg.append(el("div", { class: "note", text: `Sent to the tutor as: ${data.redacted_message}` }));
    }
    const bot = addMessage("bot", data.reply, "", true);
    bot.append(reportPanel(data.guard_report));
    state.history.push({ role: "user", content: data.redacted_message }, { role: "assistant", content: data.reply });
  } catch (error) {
    thinking.remove();
    addMessage("bot", error.message || "Something went wrong.");
  } finally {
    setBusy(false);
    input.focus();
  }
});

$("input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});

document.querySelectorAll(".mode-switch button").forEach((button) => {
  button.addEventListener("click", () => {
    state.mode = button.dataset.mode;
    document.querySelectorAll(".mode-switch button").forEach((b) => {
      const active = b === button;
      b.classList.toggle("active", active);
      b.setAttribute("aria-checked", String(active));
    });
    $("mode-hint").textContent = MODE_HINTS[state.mode];
  });
});

// ------------------------------------------------------------------ quiz

$("quiz-open").addEventListener("click", () => {
  $("quiz-form").hidden = false;
  $("quiz-topic").focus();
});
$("quiz-cancel").addEventListener("click", () => ($("quiz-form").hidden = true));

$("quiz-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const topic = $("quiz-topic").value.trim();
  const numQuestions = Math.min(10, Math.max(1, Number($("quiz-count").value) || 5));
  const difficulty = $("quiz-difficulty").value;
  $("quiz-form").hidden = true;
  addMessage("user", `Quiz me on ${topic} (${difficulty}, ${numQuestions} questions)`);
  const thinking = addMessage("bot", "Writing your quiz…", "thinking");
  setBusy(true);
  try {
    const data = await postJSON("/quiz", { topic, difficulty, num_questions: numQuestions });
    thinking.remove();
    const msg = el("div", { class: "msg bot" }, renderQuiz(data.quiz));
    msg.append(reportPanel(data.guard_report));
    log.append(msg);
    msg.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    thinking.remove();
    const msg = addMessage("bot", error.message || "Couldn't make a quiz.");
    if (error.data && error.data.guard_report) msg.append(reportPanel(error.data.guard_report));
  } finally {
    setBusy(false);
  }
});

function renderQuiz(quiz) {
  const name = `quiz-${Date.now()}`;
  const items = quiz.questions.map((q, qi) => el("li", {},
    inlineMarkdown("div", "q", q.question),
    ...q.options.map((option, oi) => el("label", { class: "opt" },
      el("input", { type: "radio", name: `${name}-${qi}`, value: String(oi) }),
      document.createTextNode(` ${option}`))),
    el("div", { class: "why", hidden: "" }),
  ));
  const list = el("ol", {}, ...items);
  const score = el("div", { class: "score" });
  const check = el("button", { type: "button", class: "secondary", text: "Check answers" });
  check.addEventListener("click", () => {
    let correct = 0;
    quiz.questions.forEach((q, qi) => {
      const item = items[qi];
      const chosen = item.querySelector("input:checked");
      item.querySelectorAll("label.opt").forEach((label, oi) => {
        label.classList.toggle("correct", oi === q.correct_option_index);
        label.classList.toggle("wrong", chosen && Number(chosen.value) === oi && oi !== q.correct_option_index);
      });
      if (chosen && Number(chosen.value) === q.correct_option_index) correct += 1;
      const why = item.querySelector(".why");
      why.innerHTML = renderInline(escapeHTML(q.explanation));
      why.hidden = false;
    });
    score.textContent = `You scored ${correct} / ${quiz.questions.length}`;
  });
  return el("div", { class: "bubble quiz" },
    el("strong", { text: `Quiz: ${quiz.topic} (${quiz.difficulty})` }), list, check, score);
}
