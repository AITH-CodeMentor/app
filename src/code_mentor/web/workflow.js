export const topics = [
  { name: "Поиск", icon: "[?]", description: "Сужай область поиска и следи за границами.", tag: "Бинарный поиск" },
  { name: "Хеш-таблицы", icon: "{ }", description: "Используй множества для поиска повторов.", tag: "Множества и словари" },
  { name: "Стек", icon: "[ ]", description: "Разбирай вложенные структуры в обратном порядке.", tag: "Парные скобки" },
];

export const fields = {
  problem: { label: "Условие задачи", limit: 15000 },
  code: { label: "Код Python", limit: 20000 },
  question: { label: "Вопрос к решению", limit: 20000 },
  text: { label: "Сообщение", limit: 20000 },
  discussion: { label: "Обсуждение знаний", limit: 10000 },
};

const choice = (label, value) => ({ label, answer: { choice: value } });

function splitChatMessage(message) {
  const fenced = /^[ \t]*```(?:python|py)?[ \t]*\n([\s\S]*?)^[ \t]*```[ \t]*$/gim;
  const blocks = [...message.matchAll(fenced)];
  if (blocks.length) {
    const first = blocks[0].index;
    return {
      before: message.slice(0, first).trim(),
      code: blocks.map((block) => block[1].trimEnd()).filter(Boolean).join("\n\n"),
      after: message.slice(first).replace(fenced, "").trim(),
    };
  }

  const statements = [
    /^(?:async\s+)?(?:def|class)\s+\w+/,
    /^(?:from\s+[\w.]+\s+)?import\s+\w+/,
    /^(?:if|elif|for|while|with|try|except|else|finally|match|case)\b.*:\s*(?:#.*)?$/,
    /^(?:(?:return|yield|raise|assert)\s+\S|(?:pass|break|continue)\s*$)/,
    /^@[\w.]+(?:\(|\s*$)/,
    /^[\w.]+(?:\[[^\]\n]*\])?\s*(?:\(|[-+*/%|&^]?=(?!=))/,
  ];
  const isPythonLine = (line) => {
    const text = line.trim();
    if (text.endsWith("?") || /^O\s*\([^()\n]+\)\s*(?:$|[-–—,:])/.test(text)) return false;
    return statements.some((pattern) => pattern.test(text));
  };
  const lines = message.split("\n");
  let first = lines.findIndex(isPythonLine);
  if (first === -1) return { before: message.trim(), code: "", after: "" };

  while (first > 0 && lines[first - 1].trimStart().startsWith("#")) first--;
  let end = first + 1;
  while (end < lines.length) {
    const line = lines[end];
    if (line.trim() && !/^[ \t#)\]}]/.test(line) && !isPythonLine(line)) break;
    end++;
  }
  return {
    before: lines.slice(0, first).join("\n").trim(),
    code: lines.slice(first, end).join("\n").trimEnd(),
    after: lines.slice(end).join("\n").trim(),
  };
}

export function chatAnswer(prompt, message, attachment = "") {
  if (prompt?.type === "knowledge_dialogue") {
    return { answer: { action: "message", text: message.trim() } };
  }
  const { before, code, after } = attachment
    ? { before: message.trim(), code: attachment, after: "" }
    : splitChatMessage(message.replace(/\r\n?/g, "\n"));
  const prose = [before, after].filter(Boolean).join("\n\n");
  if (!code && !prose) return { error: "Напиши сообщение или прикрепи файл." };
  const firstSubmission = code && (!prompt || (prompt.stage || prompt.type) === "student_case");
  const answer = {};
  if (code) answer.code = code;
  if (firstSubmission) {
    if (prose) answer.problem = before || after;
    if (before && after) answer.question = after;
  } else {
    answer.text = prose;
  }
  for (const [name, value] of Object.entries(answer)) {
    const { label, limit } = !prompt && name === "text" ? fields.problem : fields[name];
    if (value.length > limit) return { error: `${label}: не больше ${limit} символов.` };
  }
  if (!firstSubmission) answer.action = "message";
  return { answer };
}

export function controls(result) {
  if (!result || result.status === "ended") return {};

  const prompt = result.waiting_for[0]?.value;
  switch (prompt?.type) {
    case "student_case":
      return { composer: "Опиши задачу, задай вопрос или вставь код…" };
    case "clarification":
    case "solve_generated_task":
    case "new_attempt":
    case "student_action":
    case "tutoring_reply":
      return { composer: "Напиши ответ, задай вопрос или пришли код…" };
    case "free_dialogue_choice":
      return { actions: [choice("Обсудить", "yes"), choice("Не сейчас", "no")] };
    case "knowledge_dialogue":
      return {
        composer: "Напиши вопрос о своих знаниях или ошибках…",
        actions: [{ label: "Закончить обсуждение", answer: { action: "done" } }],
      };
    case "extra_task_choice":
      return { actions: [choice("Получить задание", "yes"), choice("Завершить сессию", "no")] };
    default:
      return { unsupported: true };
  }
}

export function studentMessage(answer, action, attachment) {
  const text = [
    action,
    answer.problem,
    answer.action === "message" ? answer.text : null,
    answer.question && `Вопрос: ${answer.question}`,
    answer.extra_context,
  ].filter(Boolean).join("\n\n");
  return { mine: true, text, code: answer.code, filename: attachment };
}

export function mentorMessages(previous, result) {
  const messages = [];
  const prompt = result.waiting_for[0]?.value;
  if (result.full_solution && result.full_solution !== previous?.full_solution) {
    messages.push({ text: `Полный разбор\n\n${result.full_solution}` });
  }
  if (prompt?.type === "solve_generated_task") {
    messages.push({ text: prompt.problem || result.generated_task });
  }
  if (prompt?.type === "student_action" && result.hint) {
    messages.push({ text: result.hint });
  }
  const instruction = prompt?.type === "student_case"
    ? "С какой задачей помочь? Расскажи своими словами. Код можно вставить в сообщение или прикрепить файлом."
    : prompt?.message || prompt?.question;
  if (instruction) messages.push({ text: instruction });
  if (result.status === "ended") {
    const text = result.final_status === "error_exit"
      ? ["Сессия завершилась из-за ошибки среды выполнения.", result.audit_reason].filter(Boolean).join("\n")
      : "Сессия завершена.";
    messages.push({ text });
  }
  return messages;
}
