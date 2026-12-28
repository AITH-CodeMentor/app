# Running and inspecting Code Mentor locally

Run from the repository root with Make and Docker Compose (`!reset` and `up --wait`
are required). The first build downloads dependencies. The mock tests run on an
internal Docker network with no published ports.

| Command | What it exercises | External requests during the run |
|---|---|---|
| `make test` | Offline tests, including SQLite restart, hint review and MLflow callbacks | None |
| `make test-graph` | All 41 CSV transitions, compiled workflow, chat and seven tool graphs | None |
| `make test-e2e` | Compose isolation, HTTP on a separate API, Chromium upload, reload, resume and practice | None |
| `make test-mcp` | The packaged MCP server and task provider | Public LeetCode data |
| `make test-e2e-live AUTH=api` | Live HTTP and adapter tests, including checkpoint assertions | Model, guard download and LeetCode |
| `make test-browser-live AUTH=api` | Live Chromium session, lost response, retry, revision and practice | Model, guard download and LeetCode |
| `make test-s16 AUTH=api` | Six-turn revision scenario in Chromium | Model and guard download |

The demo mentor only recognizes structured inputs, including topic cards and
attachments. Passing mock checks establishes routing and persistence behavior.
Use the live checks to assess actual replies. They consume model quota.

## What survives a run

- `scripts/compose-test.sh` assigns a fresh project name per run. It removes
  that project's containers, networks, volumes and image tags on exit. Docker's
  build cache remains. If the process is killed before cleanup, use `docker
  compose ls -a` to identify the exact `code-mentor-test-…` project before
  removing it. Leave the `code-mentor` development project alone.
- The test API stores both SQLite files in tmpfs. The live HTTP tests start
  their own loopback server inside the Python test container so they can inspect
  its temporary checkpoints. No client receives a database mount. Tests disable
  student execution and trace export; no service mounts the Docker socket.
- `make api` and `make api-real` keep separate development volumes. Local browser
  history is tied to the origin. Use different `API_PORT` values or browser
  profiles to keep demo and live history separate. This unauthenticated API
  is intended for local use only.
- Synthetic evaluations intentionally save reports and transcripts under
  `evals/runs/`. Keep these files private. They are excluded from image builds.

## Live credentials

Choose the provider on the command line. `AUTH=api` uses a read-only Compose
secret from `.secrets/openai_api_key` (one key, mode `0600`). Compose uses the
OpenAI endpoint unless you set `CODE_MENTOR_API_BASE` in your shell or `.env`.
Only use a trusted endpoint: it receives the key. Keep credentials out of the
URL. `127.0.0.1` refers to the container. Direct Python launches use
`OPENAI_API_BASE` instead.

`AUTH=chatgpt` uses the existing [local sign-in](../../README.md#run-the-live-tutor).
It mounts only `~/.config/code-mentor` for the Python service using the login.
Token refresh needs write access. Avoid simultaneous live runs sharing a login.
The browser, MCP and MLflow containers receive neither credential.

## Follow a turn

Run `make mlflow-up`, then `CODE_MENTOR_TRACING=1 make api`. Send a synthetic
attachment and open the **Code Mentor** experiment at `http://127.0.0.1:5001`.
Match `X-MLflow-Trace-Id` from the POST response to the trace. `mentor.chat`
shows the ordered tool names, stage and hint count. Expand `review_code` and
`get_hint` to inspect their subgraphs. `commit_profile` shows the write status;
`profile_snapshot` shows the change. In `own` and `practice`, `next_nodes`
identifies where the workflow paused. A completed retry reuses the saved reply.

Tracing records messages, attachments, published replies and profile evidence.
Deleting a session or running `make mlflow-down` leaves `.mlflow/` intact.
Development checkpoints can also contain intermediate model output. Use
synthetic data for debugging.
