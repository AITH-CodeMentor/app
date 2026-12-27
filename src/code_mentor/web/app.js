import { chatAnswer, controls, fields, mentorMessages, topics } from "./workflow.js?v=tutoring";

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
const historyPrefix = `${storagePrefix}history.`;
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
const composerSlot = $("#composer-slot");
const chatForm = $("#chat-form-template").content.firstElementChild;
const drawer = $("#drawer");
const profileDialog = $("#profile");
const menu = $("#menu");
const account = $("#account");
const homeForm = $("#home-form");
const homeStatus = homeForm.querySelector(".chat-status");
const chatStatus = $("#chat-status");
const historyStatus = $("#history-status");
const historyActions = $("#history-actions");
const chats = new Map();
const persistedChats = new Set();
const historyFallback = new Map();
const drafts = new Map();
const busy = new Map();
const deleting = new Set();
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
    return true;
  } catch {
    $("#notice").textContent = "Не удалось сохранить данные в браузере. Они доступны до закрытия страницы.";
    return false;
  }
}

const profile = read(profileKey) ?? { id: newId(), name: "" };
write(profileKey, profile);
account.textContent = profile.name || "Профиль";

try {
  for (const key of Object.keys(localStorage)) {
    if (!key.startsWith(chatPrefix)) continue;
    const chat = read(key);
    if (chat?.id) {
      chats.set(chat.id, chat);
      persistedChats.add(chat.id);
    }
  }
} catch {
  $("#notice").textContent = "Хранилище браузера недоступно.";
}

window.addEventListener("storage", (event) => {
  if (event.key?.startsWith(historyPrefix)) {
    historyFallback.delete(event.key.slice(historyPrefix.length));
    if (drawer.open) renderHistory();
    return;
  }
  if (!event.key?.startsWith(chatPrefix)) return;
  if (event.newValue) {
    const chat = read(event.key);
    if (!chat?.id) return;
    chats.set(chat.id, chat);
    persistedChats.add(chat.id);
    if (active === chat.id && !busy.has(chat.id)) renderChat(chat);
  } else {
    forgetChat(event.key.slice(chatPrefix.length));
  }
  if (drawer.open) renderHistory();
});

function save(chat) {
  chats.set(chat.id, chat);
  if (write(chatPrefix + chat.id, chat)) persistedChats.add(chat.id);
}

function currentChat(chatId) {
  return read(chatPrefix + chatId) ?? (persistedChats.has(chatId) ? null : chats.get(chatId));
}

function withChatLock(chatId, action) {
  return navigator.locks ? navigator.locks.request(chatPrefix + chatId, action) : action();
}

class APIError extends Error {
  constructor(response, payload) {
    super(typeof payload?.detail === "string" && response.status < 500
      ? payload.detail
      : `Сервер не смог обработать запрос (${response.status}).`);
    this.status = response.status;
  }
}

async function request(path, { method = "GET", body } = {}) {
  const options = { method, cache: "no-store" };
  if (body !== undefined) {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body);
  }
  const response = await fetch(new URL(`../${path}`, import.meta.url), options);
  if (method === "DELETE" && response.status === 204) return;
  const payload = await response.json().catch(() => null);
  if (!response.ok) throw new APIError(response, payload);
  if (!payload) throw new Error("Missing JSON response");
  return payload;
}

function deleteSession(sessionId) {
  const student = encodeURIComponent(profile.id);
  return request(`sessions/${encodeURIComponent(sessionId)}?student_id=${student}`, { method: "DELETE" });
}

function setStatus(status, text, error = false) {
  status.textContent = text;
  status.classList.toggle("error", error);
}

function historyDetails(chatId) {
  return historyFallback.get(chatId) ?? read(historyPrefix + chatId) ?? {};
}

function updateHistoryDetails(chatId, changes) {
  if (deleting.has(chatId) || !currentChat(chatId)) return;
  const details = { ...historyDetails(chatId), ...changes };
  if (write(historyPrefix + chatId, details)) historyFallback.delete(chatId);
  else historyFallback.set(chatId, details);
}

const relativeDate = new Intl.RelativeTimeFormat("ru");
const exactDate = new Intl.DateTimeFormat("ru", { dateStyle: "long", timeStyle: "short" });

function lastUsedLabel(timestamp, now) {
  const minutes = Math.floor((now - timestamp) / 60_000);
  if (minutes < 1) return "Только что";
  if (minutes < 60) return relativeDate.format(-minutes, "minute");
  if (minutes < 1440) return relativeDate.format(-Math.floor(minutes / 60), "hour");
  return relativeDate.format(-Math.floor(minutes / 1440), "day");
}

function renderHistory(focusPinFor) {
  const history = $("#history");
  const now = Date.now();
  const ordered = [...chats.values()].map((chat) => {
    const details = historyDetails(chat.id);
    return {
      chat,
      pinned: Boolean(details.pinned),
      lastUsed: Math.max(chat.updated || 0, details.openedAt || 0),
    };
  });
  ordered.sort((first, second) => Number(second.pinned) - Number(first.pinned) || second.lastUsed - first.lastUsed);
  history.replaceChildren();
  for (const { chat, pinned, lastUsed } of ordered) {
    const item = button("", () => {
      updateHistoryDetails(chat.id, { openedAt: Date.now() });
      openChat(chat);
    }, "history-item");
    item.setAttribute("aria-label", chat.title);
    item.append(element("span", chat.title, "history-title"));
    if (lastUsed) {
      const time = element("time", lastUsedLabel(lastUsed, now));
      time.id = `last-used-${chat.id}`;
      time.dateTime = new Date(lastUsed).toISOString();
      time.title = exactDate.format(lastUsed);
      item.setAttribute("aria-describedby", time.id);
      item.append(time);
    }

    const actions = historyActions.content.cloneNode(true);
    const pin = actions.querySelector(".history-pin");
    pin.title = pinned ? "Открепить чат" : "Закрепить чат";
    pin.setAttribute("aria-label", `Закрепить чат «${chat.title}»`);
    pin.setAttribute("aria-pressed", String(pinned));
    pin.disabled = deleting.has(chat.id);
    pin.addEventListener("click", () => {
      updateHistoryDetails(chat.id, { pinned: !historyDetails(chat.id).pinned });
      renderHistory(chat.id);
    });

    const remove = actions.querySelector(".history-delete");
    remove.setAttribute("aria-label", `Удалить чат «${chat.title}»`);
    remove.disabled = busy.has(chat.id) || deleting.has(chat.id);
    remove.addEventListener("click", () => void deleteChat(chat));
    item.disabled = deleting.has(chat.id);
    if (active === chat.id) item.setAttribute("aria-current", "true");
    const row = element("div", "", "history-row");
    row.append(item, actions);
    history.append(row);
    if (focusPinFor === chat.id) pin.focus();
  }
  if (!ordered.length) history.append(element("p", "Здесь появятся твои задачи."));
}

function forgetChat(chatId) {
  chats.delete(chatId);
  persistedChats.delete(chatId);
  historyFallback.delete(chatId);
  drafts.delete(chatId);
  notices.delete(chatId);
  if (active === chatId) {
    openHome();
    thread.replaceChildren();
    quick.replaceChildren();
    $("#composer-slot").replaceChildren();
    menu.focus();
  }
}

async function deleteChat(chat) {
  if (busy.has(chat.id) || deleting.has(chat.id)) return;
  if (!window.confirm(`Удалить чат «${chat.title}»? Восстановить его не получится.`)) return;
  deleting.add(chat.id);
  setStatus(historyStatus, "Удаляем чат…");
  renderHistory();
  try {
    await withChatLock(chat.id, async () => {
      const current = currentChat(chat.id);
      const sessionId = current?.result?.session_id ?? current?.sessionId;
      if (sessionId) await deleteSession(sessionId);
      try {
        localStorage.removeItem(draftPrefix + chat.id);
        localStorage.removeItem(historyPrefix + chat.id);
        localStorage.removeItem(chatPrefix + chat.id);
      } catch (error) {
        if (persistedChats.has(chat.id)) throw error;
      }
      forgetChat(chat.id);
    });
    setStatus(historyStatus, "Чат удалён.");
  } catch {
    setStatus(historyStatus, "Не удалось удалить чат. Попробуй ещё раз.", true);
  } finally {
    deleting.delete(chat.id);
    if (drawer.open) {
      renderHistory();
      if (!drawer.contains(document.activeElement)) $("#new-chat").focus();
    }
  }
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
  const title = topic || initial.text?.trim().replace(/\s+/g, " ").slice(0, 55) || "Своя задача";
  const chat = { id: newId(), title, topic, initial, updated: Date.now(), messages: [] };
  save(chat);
  openChat(chat);
  void send(chat);
}

function renderThread(messages) {
  thread.replaceChildren();
  for (const message of messages) {
    const row = element("div", "", message.mine ? "turn mine" : "turn");
    const text = message.mine ? message.text : message.text.replace(/^Подсказка \d+ из \d+\n\n/, "");
    const bubble = element("div", "", "bubble");
    const blocks = text.split(/^```(?:python|py)?[ \t]*\n([\s\S]*?)\n```[ \t]*$/gim);
    blocks.forEach((part, i) => bubble.append(i % 2 ? element("pre", part) : part));
    if (message.filename) bubble.append(element("div", message.filename, "filename"));
    if (message.code) bubble.append(element("pre", message.code));
    row.append(element("div", message.mine ? "Ты" : "CodeMentor", "speaker"), bubble);
    thread.append(row);
  }
}

function renderChat(chat) {
  const outgoing = busy.get(chat.id);
  const prompt = chat.result?.waiting_for[0]?.value;
  const welcome = !busy.has(chat.id) && !chat.pending &&
    prompt?.type === "student_case" && !chat.messages.some((message) => message.mine);
  workspace.classList.toggle("chat-welcome", welcome);
  $("#chat-welcome").hidden = !welcome;
  thread.hidden = welcome;
  heading.textContent = chat.title;
  renderThread(outgoing ? [...chat.messages, outgoing] : chat.messages);
  quick.replaceChildren();
  composerSlot.replaceChildren();
  requestAnimationFrame(() => {
    if (active !== chat.id) return;
    const taskIndex = !outgoing && prompt?.type === "solve_generated_task"
      ? chat.messages.findLastIndex((message) => !message.mine && message.text === prompt.problem)
      : -1;
    const task = thread.children[taskIndex];
    thread.scrollTop = task ? task.offsetTop - thread.firstElementChild.offsetTop : thread.scrollHeight;
  });
  const notice = notices.get(chat.id);
  if (busy.has(chat.id)) {
    setStatus(chatStatus, chat.topic && !chat.result ? "CodeMentor подбирает задачу…" : "CodeMentor готовит ответ…");
    const form = chatForm.cloneNode(true);
    form.querySelector("textarea").placeholder = "Сообщение…";
    for (const control of form.elements) control.disabled = true;
    composerSlot.append(form);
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
  const step = controls(chat.result);
  if (step.unsupported) {
    setStatus(chatStatus, "Этот шаг сессии пока недоступен в чате.", true);
    return;
  }
  for (const { label, answer } of step.actions ?? []) {
    quick.append(button(label, () => void send(chat, answer, label)));
  }
  if (step.composer) renderComposer(chat, prompt, step.composer);
}

function renderComposer(chat, prompt, placeholder) {
  const key = draftPrefix + chat.id;
  const draft = drafts.get(chat.id) ?? read(key) ?? {};
  const saveDraft = () => {
    if (!currentChat(chat.id)) return;
    drafts.set(chat.id, draft);
    write(key, draft);
  };
  const form = chatForm.cloneNode(true);
  const input = form.querySelector("textarea");
  const discussion = prompt.type === "knowledge_dialogue";
  if (discussion) {
    input.maxLength = fields.discussion.limit;
    form.querySelector(".file-picker").hidden = true;
  }
  input.placeholder = placeholder;
  input.value = draft.message ?? [
    draft.text, draft.problem, draft.extra_context, draft.question,
    draft.code && !draft.filename ? `\`\`\`python\n${draft.code}\n\`\`\`` : "",
  ].filter(Boolean).join("\n\n");
  function resizeInput() {
    const pinned = thread.scrollHeight - thread.clientHeight - thread.scrollTop <= 2;
    input.style.height = "auto";
    input.style.height = `${input.scrollHeight}px`;
    if (pinned) thread.scrollTop = thread.scrollHeight;
  }
  attachFile(form, draft, chatStatus, saveDraft, () => Boolean(input.value.trim() || draft.filename));
  input.addEventListener("input", () => {
    draft.message = input.value;
    saveDraft();
    resizeInput();
  });
  submitOnEnter(form, input);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const { answer, error } = chatAnswer(prompt, input.value, draft.filename ? draft.code : "");
    if (error) {
      setStatus(chatStatus, error, true);
      return;
    }
    void send(chat, answer, "", draft.filename);
  });
  composerSlot.append(form);
  resizeInput();
}

function submitOnEnter(form, input) {
  input.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    const submit = form.querySelector("button[type=submit]");
    if (!submit.disabled) form.requestSubmit(submit);
  });
}

function attachFile(form, draft, status, changed, canSubmit = () => true) {
  const file = form.querySelector("input[type=file]");
  const chip = form.querySelector(".file-chip");
  const submit = form.querySelector("button[type=submit]");
  const updateSubmit = () => { submit.disabled = file.disabled || !canSubmit(); };
  form.addEventListener("input", updateSubmit);
  function display() {
    updateSubmit();
    chip.replaceChildren();
    if (!draft.filename) return;
    chip.append(element("span", draft.filename), button("Убрать", () => {
      delete draft.filename;
      delete draft.code;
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
      changed();
      display();
      setStatus(status, "");
    } catch {
      setStatus(status, "Не удалось прочитать файл.", true);
    } finally {
      file.disabled = false;
      updateSubmit();
    }
  });
  display();
  return display;
}

async function send(chat, answer, label, filename) {
  if (busy.has(chat.id) || deleting.has(chat.id)) return;
  const input = answer || chat.initial;
  const text = input.messageText ?? input.text ?? "";
  const attachment = input.attachment ?? (input.filename ? input.code : undefined);
  const message = { mine: true, text: label || text, filename: filename || input.filename, code: attachment };
  const outgoing = message.text || message.code ? message : null;
  busy.set(chat.id, outgoing);
  notices.delete(chat.id);
  const restoreFocus = active === chat.id && workspace.contains(document.activeElement);
  if (active === chat.id) renderChat(chat);
  const sendRequest = async () => {
    const stored = currentChat(chat.id);
    if (!stored) return;
    if (stored.version !== chat.version) {
      chats.set(chat.id, stored);
      notices.set(chat.id, { text: "Чат обновился в другой вкладке. Проверь последний ответ." });
      return;
    }
    if (answer && (stored?.pending || chat.pending)) return;
    if (!navigator.onLine) {
      notices.set(chat.id, { text: `${offlineMessage} Подключись к сети и попробуй ещё раз.` });
      return;
    }
    try {
      if (!answer && chat.sessionId) await deleteSession(chat.sessionId);
      if (!currentChat(chat.id)) return;
      const sessionId = answer ? chat.result.session_id : newId();
      const agentTurn = answer && chat.result.waiting_for[0]?.value.type === "agent_reply";
      if (agentTurn && (!chat.retryTurn || chat.retryTurn.payload !== JSON.stringify(answer))) {
        chat.retryTurn = { id: newId(), payload: JSON.stringify(answer) };
      }
      if (!answer) chat.sessionId = sessionId;
      chat.pending = true;
      chat.version = newId();
      save(chat);
      const resume = (answer) => request(`sessions/${encodeURIComponent(sessionId)}/resume`, {
        method: "POST", body: { answer },
      });
      let result;
      if (answer) {
        result = await resume(agentTurn ? { ...answer, turn_id: chat.retryTurn.id } : answer);
      } else {
        result = await request("sessions", {
          method: "POST",
          body: {
            session_id: sessionId,
            student_id: profile.id,
            mode: "chat",
            ...(chat.topic ? { topic: chat.topic } : { text, attachment }),
          },
        });
      }
      if (!currentChat(chat.id)) return;
      if (result.session_id !== sessionId || !Array.isArray(result.waiting_for)) {
        throw new Error("Unexpected session response");
      }
      if (outgoing) chat.messages.push(outgoing);
      chat.messages.push(...mentorMessages(chat.result, result));
      const { session_id, status, waiting_for, full_solution } = result;
      chat.result = { session_id, status, waiting_for, full_solution };
      delete chat.sessionId;
      delete chat.retryTurn;
      chat.initial = {};
      if (answer && !label) {
        drafts.delete(chat.id);
        write(draftPrefix + chat.id, {});
      }
      chat.updated = Date.now();
      chat.pending = false;
      save(chat);
    } catch (error) {
      if (!currentChat(chat.id)) return;
      const text = error instanceof APIError ? error.message : offlineMessage;
      if (!answer || chat.retryTurn || error.status === 422 || error.status === 400) chat.pending = false;
      notices.set(chat.id, { text: chat.pending ? `${text} ${uncertainMessage}` : text });
      save(chat);
    }
  };
  try {
    await withChatLock(chat.id, sendRequest);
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
  const { answer, error } = chatAnswer(null, messageText, homeDraft.code);
  if (error) {
    setStatus(homeStatus, error, true);
    return;
  }
  makeChat("", { ...answer, filename: homeDraft.filename });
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
  if (!deleting.size) setStatus(historyStatus, "");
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
$("#open-own").addEventListener("click", () => openHome(true));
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
    );
    const labels = {
      self_report: "Со слов ученика",
      ungraded_revision: "Изменение до уточнения условия",
      suspected_gap: "Возможное затруднение",
      reported_misconception: "Затруднение из разговора",
      partial_understanding: "Частичное понимание",
      demonstrated_understanding: "Что получилось",
      corrected_attempt: "Исправленная попытка",
    };
    const observations = evidence.events.filter(e => labels[e.type] && e.payload.observation);
    for (const { type, payload } of observations.slice(-5).reverse()) {
      const item = element("p");
      if (payload.correction) {
        item.append(element("strong", "Исправлено: "), payload.correction, element("br"));
      }
      if (payload.application) {
        item.append(element("strong", "Применено на практике: "), payload.application, element("br"));
      }
      if (payload.reported_difficulty) {
        item.append(element("strong", "Вопрос к попытке: "), payload.reported_difficulty, element("br"));
      }
      const label = type === "suspected_gap" && payload.issue === "syntax_error"
        ? "Ошибка синтаксиса"
        : labels[type];
      item.append(element("strong", `${label}: `), payload.observation);
      stats.append(item);
    }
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
