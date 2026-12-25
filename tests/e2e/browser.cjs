const assert = require("node:assert/strict");
const { chromium } = require("playwright-core");

const base = `http://127.0.0.1:${process.env.API_PORT || 8010}`;

async function checkChat(page) {
  const sessions = new Set();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.setDefaultTimeout(120000);
  await page.goto(base);

  async function post(action, expected) {
    const [response] = await Promise.all([
      page.waitForResponse(r => r.url().startsWith(`${base}/sessions`) && r.request().method() === "POST"),
      action(),
    ]);
    const request = response.request().postDataJSON();
    if (request.session_id) sessions.add(request.session_id);
    const data = await response.json();
    assert.equal(response.status(), 200, data.detail);
    const prompt = data.waiting_for[0]?.value;
    assert.equal(prompt?.type || data.final_status, expected);
    assert.equal(data.full_solution, "");
    const message = prompt?.message || prompt?.hint || prompt?.question || "Сессия завершена.";
    await page.waitForFunction(
      text => [...document.querySelectorAll(".thread .bubble")].at(-1)?.textContent === text,
      message, { timeout: 5000 },
    );
    assert.doesNotMatch(await page.locator(".thread").innerText(), /подсказка\s*№?\s*\d|уровень подсказки/i);
    return data;
  }

  const send = (text, expected, selector = "#composer-slot textarea:enabled") => post(async () => {
    const box = page.locator(selector);
    await box.fill(text);
    await box.press("Enter");
  }, expected);
  const click = (name, expected) => post(() => page.getByRole("button", { name, exact: true }).click(), expected);

  try {
    await send("Вывести числа от 1 до 10 включительно.\n```python\nfor i in range(1,10):\n    print(i)\n```",
      "student_action", "#home-problem");
    await send("не понимаю", "tutoring_reply");
    const runtime = await send("что такое время выполнения?", "tutoring_reply");
    assert.match(runtime.waiting_for[0].value.message, /секунд/);
    await page.reload();
    const log = await send("нет, в задаче указано, что время выполнения O(log n) - что это?", "tutoring_reply");
    assert.equal(log.hints_given, 1);
    assert.match(log.waiting_for[0].value.message, /логарифм/i);
    assert.equal((await send("Дай ещё подсказку", "student_action")).hints_given, 2);
    const fixed = await send("for i in range(1,11):\n    print(i)", "student_action");
    assert.match(fixed.hint, /(?:^|\s)(верн|коррект|правильн|соответству|нет ошиб|ошиб\S* (?:нет|не))/i);
    await send("Закончить", "free_dialogue_choice");
    await click("Обсудить", "knowledge_dialogue");
    await send("Как мне проверить границы диапазона?", "knowledge_dialogue");
    await click("Закончить обсуждение", "extra_task_choice");
    await click("Завершить сессию", "finished");
    console.log("P1: own task, reload, reviewed chat, revision and finish passed");

    for (const topic of ["Поиск", "Хеш-таблицы", "Стек"]) {
      await page.goto(base);
      const card = page.locator(".card strong").filter({ hasText: new RegExp(`^${topic}$`) });
      const task = await post(() => card.click(), "solve_generated_task");
      assert.match(task.generated_task, /[а-я]/i);
      assert.ok((await page.locator(".thread").textContent()).includes(task.generated_task));
      const reply = await send("Что такое индекс?", "tutoring_reply");
      assert.equal(reply.hints_given, 0);
      if (topic === "Поиск") {
        await send("def solve(nums)\n    return nums[0]", "student_action");
        await send("Закончить", "free_dialogue_choice");
        await click("Не сейчас", "extra_task_choice");
        await click("Получить задание", "solve_generated_task");
      }
      console.log(`P2: ${topic} passed: ${task.generated_task.slice(0, 100)}`);
    }
    assert.deepEqual(errors, []);
  } finally {
    const student = await page.evaluate(() => JSON.parse(localStorage.getItem("codementor.frontend.profile")).id);
    for (const id of sessions) {
      const deleted = await page.request.delete(`${base}/sessions/${id}`, { params: { student_id: student } });
      assert.equal(deleted.status(), 204);
    }
  }
}

async function main() {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    await checkChat(await browser.newPage());
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
