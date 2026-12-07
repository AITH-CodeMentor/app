import { controls, fields, mentorMessages, ownAnswer, studentMessage, topics } from "./workflow.js";

const $ = (selector) => document.querySelector(selector);
const element = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
};
const button = (text, action, className) => {
  const node = element("button", text, className);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
};

const storagePrefix = "codementor.frontend.";
const chatPrefix = `${storagePrefix}chat.`;
const draftPrefix = `${storagePrefix}draft.`;
const profileKey = `${storagePrefix}profile`;
const newId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) =>
  byte.toString(16).padStart(2, "0")).join("");
const offlineMessage = "Соединение с сервером недоступно.";
const uncertainMessage = "Не удалось подтвердить ответ сервера. Переписка сохранена; начни новый чат, чтобы продолжить.";
const home = $("#landing");
const workspace = $("#workspace");
const heading = $("#heading");
const thread = $(".thread");
const quick = $(".quick");
const drawer = $("#drawer");
const profileDialog = $("#profile");
const menu = $("#menu");
const account = $("#account");
const homeForm = $("#home-form");
const homeStatus = homeForm.querySelector(".chat-status");
const chatStatus = $("#chat-status");
const chats = new Map();
const drafts = new Map();
const busy = new Set();
const notices = new Map();
let active;

function read(key) {
  try {
    return JSON.parse(localStorage.getItem(key));
  } catch {
    return null;
  }
}

function write(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    $("#notice").textContent = "Не удалось сохранить данные в браузере. Они доступны до закрытия страницы.";
  }
}

const profile = read(profileKey) ?? { id: newId(), name: "" };
write(profileKey, profile);
account.textContent = profile.name || "Профиль";

try {
  for (const key of Object.keys(localStorage)) {
    if (!key.startsWith(chatPrefix)) continue;
    const chat = read(key);
    if (chat?.id) chats.set(chat.id, chat);
  }
} catch {
  $("#notice").textContent = "Хранилище браузера недоступно.";
}

window.addEventListener("storage", (event) => {
  if (!event.key?.startsWith(chatPrefix) || !event.newValue) return;
  const chat = read(event.key);
  if (!chat) return;
  chats.set(chat.id, chat);
  if (active === chat.id && !busy.has(chat.id)) renderChat(chat);
  if (drawer.open) renderHistory();
});

function save(chat) {
  chats.set(chat.id, chat);
  write(chatPrefix + chat.id, chat);
}

class APIError extends Error {
  constructor(response, payload) {
    super(typeof payload?.detail === "string" && response.status < 500
      ? payload.detail
      : `Сервер не смог обработать запрос (${response.status}).`);
    this.status = response.status;
  }
}

async function request(path, body) {
  const options = body === undefined ? { cache: "no-store" } : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const response = await fetch(new URL(`../${path}`, import.meta.url), options);
  const payload = await response.json().catch(() => null);
  if (!response.ok) throw new APIError(response, payload);
  if (!payload) throw new Error("Missing JSON response");
  return payload;
}

function setStatus(status, text, error = false) {
  status.textContent = text;
  status.classList.toggle("error", error);
}

function renderHistory() {
  const history = $("#history");
  const ordered = [...chats.values()].sort((first, second) => second.updated - first.updated);
  history.replaceChildren();
  for (const chat of ordered) {
    const item = button(chat.title, () => openChat(chat), "history-item");
    if (active === chat.id) item.setAttribute("aria-current", "true");
    history.append(item);
  }
  if (!ordered.length) history.append(element("p", "Здесь появятся твои задачи."));
}

function setView(chatId) {
  active = chatId;
  const url = new URL(location.href);
  url.searchParams.delete("chat");
  if (chatId) {
    url.searchParams.set("chat", chatId);
    url.hash = "";
  }
  history.replaceState(null, "", url);
  home.hidden = Boolean(chatId);
  $("footer").hidden = home.hidden;
  workspace.hidden = !home.hidden;
  drawer.close();
}

function openHome(focus = false) {
  setView(null);
  if (focus) {
    window.scrollTo(0, 0);
    $("#home-problem").focus();
  }
}

function openChat(chat) {
  setView(chat.id);
  renderChat(chat);
  window.scrollTo(0, 0);
  heading.focus();
}

function makeChat(topic, initial) {
  const title = topic || initial.problem?.trim().replace(/\s+/g, " ").slice(0, 55) || "Своя задача";
  const chat = { id: newId(), title, topic, initial, updated: Date.now(), messages: [] };
  save(chat);
  openChat(chat);
  void send(chat);
}

function renderThread(messages) {
  thread.replaceChildren();
  for (const message of messages) {
    const row = element("div", "", message.mine ? "turn mine" : "turn");
    const bubble = element("div", message.text, "bubble");
    if (message.filename) bubble.append(element("div", message.filename, "filename"));
    if (message.code) bubble.append(element("pre", message.code));
    row.append(element("div", message.mine ? "Ты" : "CodeMentor", "speaker"), bubble);
    thread.append(row);
  }
  thread.scrollTop = thread.scrollHeight;
}

function renderChat(chat) {
  heading.textContent = chat.title;
  renderThread(chat.messages);
  quick.replaceChildren();
  $("#composer-slot").replaceChildren();
  const notice = notices.get(chat.id);
  if (busy.has(chat.id)) {
    setStatus(chatStatus, "CodeMentor готовит ответ…");
    return;
  }
  if (chat.pending && chat.result) {
    setStatus(chatStatus, notice?.text || uncertainMessage, true);
    quick.append(button("Новый чат", () => openHome(true)));
    return;
  }
  setStatus(chatStatus, notice?.text || "", Boolean(notice));
  if (!chat.result) {
    quick.append(button("Повторить запуск", () => void send(chat)));
    return;
  }
  if (chat.result.status === "ended") {
    quick.append(button("Новый чат", () => openHome(true)));
    if (chat.topic) quick.append(button("Ещё задача по теме", () => makeChat(chat.topic, {})));
    return;
  }
  const step = controls(chat.result, Boolean(chat.topic));
  if (step.unsupported) {
    setStatus(chatStatus, "Этот шаг сессии пока недоступен в чате.", true);
    return;
  }
  for (const { label, answer } of step.actions ?? []) {
    quick.append(button(label, () => void send(chat, answer, label)));
  }
  if (step.composer || step.inputs) renderComposer(chat, step);
}

function renderComposer(chat, step) {
  const key = draftPrefix + chat.id;
  const draft = drafts.get(chat.id) ?? read(key) ?? {};
  const saveDraft = () => {
    drafts.set(chat.id, draft);
    write(key, draft);
  };
  const form = $("#chat-form-template").content.firstElementChild.cloneNode(true);
  const prompt = chat.result.waiting_for[0].value;
  if (step.composer) {
    renderOwnComposer(form, chat, prompt, step.composer, draft, saveDraft);
    $("#composer-slot").append(form);
    return;
  }
  const formFields = form.querySelector(".fields");
  for (const name of step.inputs) {
    const field = fields[name];
    const label = element("label", field.label);
    const input = document.createElement("textarea");
    input.name = name;
    input.rows = field.rows;
    input.maxLength = field.limit;
    input.required = step.required?.includes(name) ?? false;
    input.value = draft[name] || "";
    if (name === "code") {
      input.className = "code";
      input.spellcheck = false;
    }
    label.append(input);
    formFields.append(label);
  }
  const code = form.elements.namedItem("code");
  form.querySelector(".file-picker").hidden = !code;
  const displayFile = attachFile(form, draft, chatStatus, saveDraft, code);
  form.addEventListener("input", (event) => {
    if (event.target.tagName !== "TEXTAREA") return;
    if (event.target === code && draft.filename) {
      delete draft.filename;
      displayFile();
    }
    draft[event.target.name] = event.target.value;
    saveDraft();
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const answer = { ...step.answer };
    for (const name of step.inputs) {
      const value = form.elements.namedItem(name).value;
      if (value.trim()) answer[name] = name === "code" ? value : value.trim();
    }
    if (step.required?.some((name) => !answer[name]) || !step.inputs.some((name) => answer[name])) {
      setStatus(chatStatus, "Заполни поля перед отправкой.", true);
      return;
    }
    void send(chat, answer, "", draft.filename);
  });
  $("#composer-slot").append(form);
}

function renderOwnComposer(form, chat, prompt, placeholder, draft, saveDraft) {
  const input = document.createElement("textarea");
  input.className = "chat-message";
  input.rows = 3;
  input.maxLength = 55000;
  input.placeholder = placeholder;
  input.setAttribute("aria-label", "Сообщение");
  input.value = draft.message ?? [
    draft.problem, draft.extra_context, draft.question,
    draft.code && !draft.filename ? `\`\`\`python\n${draft.code}\n\`\`\`` : "",
  ].filter(Boolean).join("\n\n");
  form.querySelector(".fields").replaceWith(input);
  attachFile(form, draft, chatStatus, saveDraft);
  input.addEventListener("input", () => {
    draft.message = input.value;
    saveDraft();
  });
  submitOnEnter(form, input);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const { answer, error } = ownAnswer(prompt, input.value, draft.filename ? draft.code : "");
    if (error) {
      setStatus(chatStatus, error, true);
      return;
    }
    void send(chat, answer, "", draft.filename, input.value);
  });
}

function submitOnEnter(form, input) {
  input.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    const submit = form.querySelector("button[type=submit]");
    if (!submit.disabled) form.requestSubmit(submit);
  });
}

function attachFile(form, draft, status, changed, code) {
  const file = form.querySelector("input[type=file]");
  const chip = form.querySelector(".file-chip");
  const submit = form.querySelector("button[type=submit]");
  function display() {
    chip.replaceChildren();
    if (!draft.filename) return;
    chip.append(element("span", draft.filename), button("Убрать", () => {
      delete draft.filename;
      delete draft.code;
      if (code) code.value = "";
      changed();
      display();
    }));
  }
  file.addEventListener("change", async () => {
    const [selected] = file.files;
    file.value = "";
    if (!selected) return;
    if (!/\.(py|txt)$/i.test(selected.name) || selected.size > 100 * 1024) {
      setStatus(status, "Выбери файл .py или .txt размером до 100 КБ.", true);
      return;
    }
    submit.disabled = true;
    file.disabled = true;
    try {
      const content = await selected.text();
      if (!content.trim() || content.length > fields.code.limit || content.includes("\0")) {
        setStatus(status, "В файле должен быть текст: до 20 000 символов кода.", true);
        return;
      }
      if (!form.isConnected) return;
      draft.filename = selected.name;
      draft.code = content;
      if (code) code.value = content;
      changed();
      display();
      setStatus(status, "");
    } catch {
      setStatus(status, "Не удалось прочитать файл.", true);
    } finally {
      submit.disabled = false;
      file.disabled = false;
    }
  });
  display();
  return display;
}

async function send(chat, answer, label, filename, messageText) {
  if (busy.has(chat.id)) return;
  busy.add(chat.id);
  notices.delete(chat.id);
  const restoreFocus = active === chat.id && workspace.contains(document.activeElement);
  if (active === chat.id) renderChat(chat);
  const sendRequest = async () => {
    const stored = read(chatPrefix + chat.id);
    if (stored && stored.version !== chat.version) {
      chats.set(chat.id, stored);
      notices.set(chat.id, { text: "Чат обновился в другой вкладке. Проверь последний ответ." });
      return;
    }
    if (answer && (stored?.pending || chat.pending)) return;
    if (!navigator.onLine) {
      notices.set(chat.id, { text: `${offlineMessage} Подключись к сети и попробуй ещё раз.` });
      return;
    }
    chat.pending = true;
    chat.version = newId();
    save(chat);

    try {
      const sessionId = answer ? chat.result.session_id : newId();
      const result = answer
        ? await request(`sessions/${encodeURIComponent(sessionId)}/resume`, { answer })
        : await request("sessions", {
          session_id: sessionId,
          student_id: profile.id,
          mode: chat.topic ? "practice" : "own",
          topic: chat.topic,
          problem: chat.initial.problem || "",
          code: chat.initial.code || "",
          question: chat.initial.question || "",
        });
      if (result.session_id !== sessionId || !Array.isArray(result.waiting_for)) {
        throw new Error("Unexpected session response");
      }
      const attachment = filename || chat.initial.filename;
      const rawMessage = messageText ?? chat.initial.messageText;
      const message = rawMessage === undefined
        ? studentMessage(answer || chat.initial, label, attachment)
        : { mine: true, text: rawMessage, filename: attachment, code: attachment ? (answer || chat.initial).code : "" };
      if (message.text || message.code) chat.messages.push(message);
      chat.messages.push(...mentorMessages(chat.result, result));
      const { session_id, status, waiting_for, hints_given, full_solution } = result;
      chat.result = { session_id, status, waiting_for, hints_given, full_solution };
      chat.initial = {};
      if (answer && !label) {
        drafts.delete(chat.id);
        write(draftPrefix + chat.id, {});
      }
      chat.updated = Date.now();
      chat.pending = false;
      save(chat);
    } catch (error) {
      const text = error instanceof APIError ? error.message : offlineMessage;
      if (!answer || error.status === 422) chat.pending = false;
      notices.set(chat.id, { text: chat.pending ? `${text} ${uncertainMessage}` : text });
      save(chat);
    }
  };
  try {
    if (navigator.locks) {
      await navigator.locks.request(chatPrefix + chat.id, sendRequest);
    } else {
      await sendRequest();
    }
  } catch {
    notices.set(chat.id, { text: "Не удалось отправить запрос. Попробуй ещё раз." });
  } finally {
    busy.delete(chat.id);
    if (active === chat.id) {
      renderChat(chats.get(chat.id));
      if (restoreFocus && document.activeElement === document.body) {
        (workspace.querySelector(".quick button, .composer textarea") || heading).focus({ preventScroll: true });
      }
    }
    if (drawer.open) renderHistory();
  }
}

const homeDraft = {};
const showHomeFile = attachFile(homeForm, homeDraft, homeStatus, () => {});
submitOnEnter(homeForm, $("#home-problem"));
homeForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const messageText = $("#home-problem").value;
  const { answer, error } = ownAnswer(null, messageText, homeDraft.code);
  if (error) {
    setStatus(homeStatus, error, true);
    return;
  }
  makeChat("", { ...answer, filename: homeDraft.filename, messageText });
  homeForm.reset();
  delete homeDraft.code;
  delete homeDraft.filename;
  showHomeFile();
  setStatus(homeStatus, "");
});

for (const topic of topics) {
  const card = button("", () => makeChat(topic.name, {}), "card");
  card.append(
    element("span", topic.icon, "symbol"),
    element("strong", topic.name),
    element("small", topic.description),
    element("span", `Python / ${topic.tag}`, "meta"),
  );
  card.firstChild.setAttribute("aria-hidden", "true");
  $("#cards").append(card);
}

menu.addEventListener("click", () => {
  renderHistory();
  drawer.showModal();
  menu.setAttribute("aria-expanded", "true");
});
drawer.addEventListener("close", () => menu.setAttribute("aria-expanded", "false"));
for (const dialog of [drawer, profileDialog]) {
  dialog.querySelector(".plain").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (event) => {
    if (event.target !== dialog) return;
    const bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right ||
        event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
  });
}
$("#new-chat").addEventListener("click", () => openHome(true));
$("#open-own").addEventListener("click", () => makeChat("", {}));
$(".logo").addEventListener("click", (event) => {
  event.preventDefault();
  openHome(true);
});
for (const link of document.querySelectorAll("nav a")) {
  link.addEventListener("click", () => openHome());
}

account.addEventListener("click", async () => {
  $("#profile-name").value = profile.name;
  const stats = $("#profile-stats");
  setStatus(stats, "Загружаем учебные наблюдения…");
  profileDialog.showModal();
  try {
    const evidence = await request(`students/${encodeURIComponent(profile.id)}/profile`);
    const formatter = new Intl.NumberFormat("ru");
    stats.replaceChildren(
      element("div", `Недавних учебных событий: ${formatter.format(evidence.events.length)}`),
      element("div", `Недавних реплик в обсуждениях: ${formatter.format(evidence.recent_chat.length)}`),
    );
    if (evidence.note) stats.append(element("p", evidence.note));
  } catch {
    setStatus(stats, "Не удалось загрузить учебные наблюдения.", true);
  }
});
$("#profile-form").addEventListener("submit", (event) => {
  event.preventDefault();
  profile.name = $("#profile-name").value.trim();
  write(profileKey, profile);
  account.textContent = profile.name || "Профиль";
  profileDialog.close();
});

const remembered = chats.get(new URL(location.href).searchParams.get("chat"));
if (remembered) openChat(remembered);
