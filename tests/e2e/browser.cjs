const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const { writeFileSync } = require("node:fs");
const { resolve } = require("node:path");
const { chromium } = require("playwright-core");

const base = process.env.MENTOR_URL;
assert.ok(base, "Run this check against the isolated Compose API");
const scenario = process.argv[2] || "--mock";
assert.ok(["--mock", "--live", "--s16"].includes(scenario));

async function checkRevision(page, send, output) {
  const messages = JSON.parse(execFileSync(process.env.PYTHON || "python3", ["-c", `
import json, sys, tomllib
with open(sys.argv[1], "rb") as file:
    lesson = tomllib.load(file)["lessons"]["boundary_typo"]
print(json.dumps([lesson["opening"], *(move["text"] for move in lesson["followups"])]))
`, resolve(__dirname, "../../evals/synthetic/stories.toml")], { encoding: "utf8" }));
  const results = [];
  let session;
  for (const [i, input] of messages.entries()) {
    const data = await send(input, "agent_reply", i === 0 ? "#home-problem" : undefined);
    session ??= data.session_id;
    assert.equal(data.session_id, session);
    const student = await page.evaluate(() => JSON.parse(localStorage.getItem("codementor.frontend.profile")).id);
    const response = await page.request.get(`${base}/students/${student}/profile`);
    assert.equal(response.status(), 200);
    const turn = {
      input, reply: data.waiting_for[0].value.message, hints: data.hints_given,
      trace: data.trace, profile: await response.json(),
    };
    results.push(turn);
    console.log(`S16 turn ${i + 1}: ${turn.hints} hints`);
    if (i === 3) {
      await page.locator("#account").click();
      await page.locator("#profile-stats p").first().waitFor({ timeout: 5000 });
      turn.profileText = await page.locator("#profile-stats").innerText();
      await page.keyboard.press("Escape");
      await page.reload();
    }
  }
  if (output) writeFileSync(output, JSON.stringify({ session, results }, null, 2), { flag: "wx" });
  checkRevisionResults(results);
}

function checkRevisionResults(results) {
  const [, , explanation, revision, confirmation, final] = results;
  assert.doesNotMatch(explanation.reply, /оставь (?:вывод )?ученику|какой результат ты ожидаешь в нём/i);
  const progress = revision.profile.learning_progress;
  const boundary = revision.profile.events.find(e => e.payload.corrected_concept)?.payload.corrected_concept;
  assert.ok(boundary && boundary !== "python_syntax");
  assert.equal(progress[boundary].type, "corrected_attempt");
  assert.equal(progress.python_syntax.type, "suspected_gap");
  assert.ok(revision.hints <= 1);
  assert.match(revision.profileText, /Исправлено:/);
  assert.match(revision.profileText, /Ошибка синтаксиса:.*в строке 1/);
  assert.match(revision.reply, /исправ|измен|верн|правильн|коррект|включ|вошл|попад|до 10/i);
  assert.match(revision.reply, /строк|синтакс|заголов|опечат/i);
  assert.doesNotMatch([revision.profileText, revision.reply, confirmation.reply].join(" "), /\bfor\b|букв[ауые]\s+[`«"]?f\b/i);
  assert.doesNotMatch(confirmation.reply, /\?\s*$|появится в выводе|программа (?:выведет|напечатает)/i);
  assert.match(confirmation.reply, /10|десят/i);
  assert.equal(confirmation.hints, revision.hints);
  assert.deepEqual(confirmation.profile, revision.profile);
  assert.equal(final.hints, 0);
  assert.deepEqual(final.profile.learning_progress[boundary], progress[boundary]);
  assert.equal(final.profile.learning_progress.python_syntax.type, "corrected_attempt");
  assert.match(final.profile.learning_progress.python_syntax.last_correction, /\bfor\b/);
  assert.match(final.reply, /верн|правильн|коррект|соответству|получилось/i);
}

async function checkChat(page) {
  const sessions = new Set();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.setDefaultTimeout(scenario === "--mock" ? 10000 : 180000);
  await page.goto(base);

  async function post(action, expected, outgoing) {
    const [response] = await Promise.all([
      page.waitForResponse(r => r.url().startsWith(`${base}/sessions`) && r.request().method() === "POST"),
      action(),
    ]);
    const request = response.request().postDataJSON();
    if (outgoing) {
      if (request.answer) {
        assert.ok(request.answer.turn_id);
        assert.deepEqual(request.answer, { action: "message", turn_id: request.answer.turn_id, ...outgoing });
      } else {
        assert.deepEqual(request, {
          session_id: request.session_id, student_id: request.student_id, mode: "chat", ...outgoing,
        });
      }
    }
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
    if (scenario === "--s16") data.trace = response.headers()["x-mlflow-trace-id"];
    return data;
  }

  const send = (text, expected, selector = "#composer-slot textarea:enabled", attachment) => post(async () => {
    const box = page.locator(selector);
    await box.fill(text);
    await box.press("Enter");
  }, expected, attachment ? { text, attachment } : { text });
  async function submitFile() {
    const file = "print(42)\n";
    await page.locator("#home-form input[type=file]").setInputFiles({
      name: "answer.py", mimeType: "text/plain", buffer: Buffer.from(file),
    });
    await page.locator("#home-form .file-chip span").waitFor();
    const result = await send("Задание — вывести 42. Проверь файл.", "agent_reply", "#home-problem", file);
    assert.equal(await page.locator(".mine pre").textContent(), file);
    return result;
  }

  try {
    if (scenario === "--mock") {
      // The demo mentor classifies explicit attachments and topic cards deterministically.
      const first = await submitFile();
      assert.equal(first.hints_given, 1);
      await page.reload();
      assert.equal(await page.locator(".mine pre").textContent(), "print(42)\n");
      const followup = await send("Объясни подробнее", "agent_reply");
      assert.equal(followup.session_id, first.session_id);
      assert.equal(followup.hints_given, 1);
      await page.goto(base);
      const card = page.locator(".card strong").filter({ hasText: /^Стек$/ });
      const practice = await post(() => card.click(), "agent_reply");
      assert.match(practice.generated_task, /Демо-задание.*Стек/);
      assert.equal(practice.hints_given, 0);
      assert.notEqual(practice.session_id, first.session_id);
      assert.deepEqual(errors, []);
      console.log("Mock browser: upload, reload, resume and new practice chat passed");
      return;
    }
    if (scenario === "--s16") {
      await checkRevision(page, send, process.argv[3]);
      assert.deepEqual(errors, []);
      return;
    }
    await send("Вывести числа от 1 до 10 включительно.\n```python\nfor i in range(1,10):\n    print(i)\n```",
      "agent_reply", "#home-problem");
    assert.equal(await page.locator(".mine pre").innerText(), "for i in range(1,10):\n    print(i)");
    console.log("Raw fenced message reached /sessions intact; rendered as a block");
    const simple = await send("не понимаю, объясни как для школьника на примере", "agent_reply");
    assert.equal(simple.hints_given, 1);
    assert.doesNotMatch(simple.waiting_for[0].value.message, /Не удалось проверить|range\(1,\s*11/);
    const runtime = await send("что такое время выполнения?", "agent_reply");
    assert.match(runtime.waiting_for[0].value.message, /врем|секунд/i);
    await page.reload();
    const log = await send("что означает O(log n)?", "agent_reply");
    assert.equal(log.hints_given, 1);
    assert.match(log.waiting_for[0].value.message, /логарифм|(?:вдвое|пополам|половин)[\s\S]*шаг|шаг[\s\S]*(?:вдвое|пополам|половин)/i);
    const composer = page.locator("#composer-slot textarea:enabled");
    let committed;
    await page.route("**/resume", async route => {
      const response = await route.fetch({ timeout: 90000 });
      committed = await response.json();
      await route.abort("failed");
    }, { times: 1 });
    await composer.fill("Дай ещё подсказку");
    await Promise.all([
      page.waitForEvent("requestfailed", r => r.url().endsWith("/resume")),
      composer.press("Enter"),
    ]);
    assert.equal(committed.hints_given, 2);
    assert.equal(await composer.inputValue(), "Дай ещё подсказку");
    const replay = await post(() => composer.press("Enter"), "agent_reply");
    assert.deepEqual(replay, committed);
    console.log("Lost response: retry restored the same hint, count=2");
    const fixed = await send("for i in range(1,11):\n    print(i)", "agent_reply");
    assert.match(fixed.waiting_for[0].value.message, /верн|коррект|правильн|соответству|нет ошиб|ошиб\S* (?:нет|не)/i);
    assert.equal(fixed.hints_given, 0);
    await page.locator("#account").click();
    await page.locator("#profile-stats").getByText("Исправленная попытка:", { exact: true }).waitFor();
    await page.keyboard.press("Escape");
    console.log("P1: own task, simplification, reload, hint, revision passed");

    await page.goto(base);
    await submitFile();
    console.log("Explicit attachment sent separately and preserved");

    for (const topic of ["Поиск", "Хеш-таблицы", "Стек"]) {
      await page.goto(base);
      const card = page.locator(".card strong").filter({ hasText: new RegExp(`^${topic}$`) });
      const task = await post(() => card.click(), "agent_reply");
      assert.match(task.generated_task, /[а-я]/i);
      assert.ok((await page.locator(".thread").textContent()).includes(task.generated_task));
      const reply = await send("Что такое индекс?", "agent_reply");
      assert.equal(reply.hints_given, 0);
      if (topic === "Поиск") {
        await send("def solve(nums)\n    return nums[0]", "agent_reply");
        const other = await send("Дай новую задачу по теме стек", "agent_reply");
        assert.notEqual(other.generated_task, task.generated_task);
        assert.equal(other.hints_given, 0);
      }
      console.log(`P2: ${topic} passed`);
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
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH, headless: true });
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
