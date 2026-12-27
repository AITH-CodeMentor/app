export const topics = [
  { name: "Поиск", icon: "[?]", description: "Сужай область поиска и следи за границами.", tag: "Бинарный поиск" },
  { name: "Хеш-таблицы", icon: "{ }", description: "Используй множества для поиска повторов.", tag: "Множества и словари" },
  { name: "Стек", icon: "[ ]", description: "Разбирай вложенные структуры в обратном порядке.", tag: "Парные скобки" },
];

export const fields = {
  code: { label: "Код Python", limit: 20000 },
  text: { label: "Сообщение", limit: 55000 },
  discussion: { label: "Обсуждение знаний", limit: 10000 },
};

const choice = (label, value) => ({ label, answer: { choice: value } });

export function chatAnswer(prompt, message, attachment = "") {
  if (!message.trim() && !attachment) return { error: "Напиши сообщение или прикрепи файл." };
  const { label, limit } = prompt?.type === "knowledge_dialogue" ? fields.discussion : fields.text;
  if (message.length > limit) return { error: `${label}: не больше ${limit} символов.` };
  const answer = { text: message };
  if (prompt) answer.action = "message";
  if (attachment) answer.attachment = attachment;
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
    case "agent_reply":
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
