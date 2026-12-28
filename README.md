# Code Mentor

<img src="src/code_mentor/web/computer.png" align="right" width="146" alt="">

Code Mentor is a Russian-language AI tutor for beginners learning Python. It reviews your code, offers hints one at a time, and tracks recurring mistakes and corrections across exercises.

[For learners](#for-learners) · [Architecture](#architecture) · [Developer setup](#developer-setup) · [Evaluation](#evaluation)

## For learners

When a test fails and you’re studying on your own, you can get feedback on your reasoning while you work out the fix. Here’s an example in English:

> **You:** I want to print 1 through 5. Why does `for i in range(1, 5): print(i)` stop at 4?<br>
> **Mentor:** Which numbers would you expect from `range(1, 3)`?<br>
> **You:** Just 1 and 2. So `range` excludes the stop value. I’ll try `range(1, 6)`.

1. **Start a chat.** Describe the task and expected output. Paste your code or attach a `.py` or `.txt` file. For a new exercise, pick a topic under **Темы** (Topics).
2. **Ask for a hint.** Each hint gets more specific. Asking for clarification doesn’t use up the next hint. After three hints on the same issue, you can ask for a worked solution.
3. **Check your fix.** Send the revised code in the same chat, then ask for a similar exercise. **Профиль** (Profile) shows past difficulties and corrections. Resume a conversation under **Чаты** (Chats) in the same browser.

## Architecture

[![A chat turn in LangGraph: intent classification, context, seven tools and conditional profile updates](docs/chat-architecture.svg)](https://miro.com/app/board/uXjVEMarPxs=/?moveToWidget=3458764694344186743)

The [LangGraph agent](src/code_mentor/agent.py) classifies each new chat message once. The model chooses from the [available tools](src/code_mentor/chat_tools.py), each implemented as a [subgraph](src/code_mentor/subflows.py). It can review code and check a hint for spoilers in one turn. The task, code, and hint count survive chat summarization. SQLite stores session checkpoints and learner profiles separately. [View in Miro](https://miro.com/app/board/uXjVEMarPxs=/?moveToWidget=3458764694344186743)

## Developer setup

Run the [Make commands](Makefile) from the repository root in a Unix shell with Docker Compose (`docker compose`, including `!reset` and `up --wait`). The first build downloads dependencies. Both modes serve the chat at [127.0.0.1:8000](http://127.0.0.1:8000/) with student code execution disabled. The API has no authentication; keep it local.

**Demo:** Run `make api`, then pick a topic or attach a `.py` file. The demo uses scripted replies and needs no credentials. Use the live tutor for free-form questions and code feedback. Stop with `Ctrl+C`.

Demo and live sessions persist in separate Docker volumes. The browser stores chat history by origin. To keep the two histories separate, use a different port for the demo, e.g. `make api API_PORT=8001`.

### Run the live tutor

Compose starts FastAPI and a LeetCode MCP server for practice problems. Run as a non-root user and choose one sign-in method. The model provider receives messages and code, so remove secrets before submitting them.

**ChatGPT** (also used for evaluation) requires **Python 3.11+** on the host:

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
cp -n .env.example .env
python -m code_mentor.chatgpt  # complete sign-in in your browser
make api-real AUTH=chatgpt
```

Compose mounts `~/.config/code-mentor` with write access so the tutor can refresh the login.

**API key:** Create `.secrets/` and save only the key in `.secrets/openai_api_key` (mode `0600`). Run `make api-real AUTH=api`. Compose sends the key to OpenAI by default. To use a different trusted provider, set `CODE_MENTOR_API_BASE` explicitly. Compose ignores `OPENAI_API_BASE` from other clients.

- **Models:** [`.env.example`](.env.example) lists the defaults: `CODE_MENTOR_CHATGPT_MODEL=gpt-6-luna` and `OPENAI_MODEL=gpt-4.1-mini`. Overrides in `.env` must support tool calls and structured outputs.
- **First live chat message:** The [local input filter](src/code_mentor/guard.py) downloads `Horizon-Labs/prompt-injection-guard-base` (~644 MiB) and runs on CPU. The container's temporary cache is cleared when it stops.
- **Optional tracing:** Run `make mlflow-up`, then start the tutor with `CODE_MENTOR_TRACING=1 make api` or `CODE_MENTOR_TRACING=1 make api-real AUTH=chatgpt`. The demo ignores `.env`. [MLflow](http://127.0.0.1:5001/) retains messages and code after chat deletion and `make mlflow-down`.

## Evaluation

**Without model access:** `make test` runs the offline suite, `make test-graph` checks graph wiring, and `make test-e2e` tests HTTP and Chromium in an isolated mock stack. `make eval-synthetic-list` lists the scenarios. See the [E2E runbook](tests/e2e/README.md) for live HTTP and browser checks.

**Live evaluation:** Follow the [ChatGPT setup](#run-the-live-tutor) through sign-in. Compose starts its own LeetCode MCP server and runs the tutor with temporary databases. Each run consumes model quota.

| Simulated student | Tutor and hint reviewer | External judge |
|---|---|---|
| `gpt-6-luna` | `gpt-6.2-sol` | `gpt-6.3-astra` |

Choose one suite:

```bash
make eval-synthetic-smoke                     # 5 scenarios
make eval-synthetic                           # 51 scenarios, once each
make eval-synthetic-benchmark EVAL_WORKERS=4  # 158 runs, including holdouts
```

In `evals/runs/<timestamp>/`, open `scorecard.md` for scores and `report.md` for lesson reviews and links to the saved transcripts. Compose evaluations disable MLflow export. Keep the run directory private.

[Model configuration](evals/synthetic/config.toml) · [Evaluation guide](evals/synthetic/README.md) · [API and tracing reference](docs/REFERENCE.md)
