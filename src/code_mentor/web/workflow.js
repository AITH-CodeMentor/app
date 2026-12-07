export const topics = [
  { name: "Поиск", icon: "[?]", description: "Сужай область поиска и следи за границами.", tag: "Бинарный поиск" },
  { name: "Хеш-таблицы", icon: "{ }", description: "Используй множества для поиска повторов.", tag: "Множества и словари" },
  { name: "Стек", icon: "[ ]", description: "Разбирай вложенные структуры в обратном порядке.", tag: "Парные скобки" },
];

export const fields = {
  problem: { label: "Условие задачи", limit: 15000, rows: 2 },
  code: { label: "Код Python", limit: 20000, rows: 4 },
  question: { label: "Вопрос к решению", limit: 20000, rows: 2 },
  extra_context: { label: "Уточнение", limit: 10000, rows: 2 },
  text: { label: "Сообщение", limit: 10000, rows: 2 },
};

const choice = (label, value) => ({ label, answer: { choice: value } });

function ownComposer(prompt) {
  if (prompt?.type === "student_case") return "Опиши задачу, задай вопрос или вставь код…";
  if (["new_attempt", "solve_generated_task"].includes(prompt?.type)) {
    return "Вставь код Python или прикрепи файл…";
  }
  if (prompt?.type === "clarification") return "Ответь на вопрос CodeMentor…";
  return "";
}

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
  const isPythonLine = (line) => statements.some((pattern) => pattern.test(line.trim()));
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

export function ownAnswer(prompt, message, attachment = "") {
  const { before, code, after } = attachment
    ? { before: message.trim(), code: attachment, after: "" }
    : splitChatMessage(message.replace(/\r\n?/g, "\n"));
  const prose = [before, after].filter(Boolean).join("\n\n");
  const instruction = prompt?.message || "";
  const codeStep = ["new_attempt", "solve_generated_task"].includes(prompt?.type) ||
    instruction.startsWith("Пришли свою попытку решения") || instruction.startsWith("Код слишком длинный");
  const problemStep = !prompt || prompt.type === "student_case" ||
    instruction.startsWith("Пришли условие задачи") || instruction.startsWith("Условие слишком длинное");
  const answer = {};
  if (code) answer.code = code;
  if (prose) {
    if (!answer.code && codeStep) {
      answer.code = message;
    } else if (problemStep) {
      answer.problem = before || after;
      if (before && after) answer.question = after;
    } else if (codeStep) {
      answer.question = prose;
    } else {
      answer.extra_context = prose;
    }
  }
  for (const [name, value] of Object.entries(answer)) {
    const { label, limit } = fields[name];
    if (value.length > limit) return { error: `${label}: не больше ${limit} символов.` };
  }
  if (codeStep && !answer.code) return { error: "Вставь код Python или прикрепи файл." };
  if (!Object.keys(answer).length) return { error: "Напиши сообщение или прикрепи файл." };
  return { answer };
}

export function controls(result, practice) {
  if (!result || result.status === "ended") return {};

  const prompt = result.waiting_for[0]?.value;
  switch (prompt?.type) {
    case "student_case":
      return { composer: ownComposer(prompt) };
    case "clarification":
      if (practice) return { inputs: ["extra_context", "problem", "code", "question"] };
      return { composer: ownComposer(prompt) };
    case "solve_generated_task":
    case "new_attempt":
      if (!practice) return { composer: ownComposer(prompt) };
      return { inputs: ["code", "question"], required: ["code"] };
    case "student_action":
      return {
        actions: [
          { label: "Новая попытка", answer: { action: "new_attempt" } },
          { label: result.hints_given >= 3 ? "Показать разбор" : "Нужна подсказка", answer: { action: "request_hint" } },
          { label: "Завершить разбор", answer: { action: "finish" } },
        ].filter(({ answer }) => prompt.actions.includes(answer.action)),
      };
    case "free_dialogue_choice":
      return { actions: [choice("Обсудить", "yes"), choice("Не сейчас", "no")] };
    case "knowledge_dialogue":
      return {
        inputs: ["text"], required: ["text"], answer: { action: "message" },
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
    messages.push({ text: `Подсказка ${result.hint_level} из 3\n\n${result.hint}` });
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
