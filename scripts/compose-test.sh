#!/bin/sh
# Each test run owns its containers, networks and image tags. Never tear down dev.
set -eu
suite=${1:?Specify a suite}
shift
env_file=/dev/null
project="code-mentor-test-$(od -An -N8 -tx1 /dev/urandom | tr -d ' \n')"
files="-f docker-compose.yml"
provider=
unset COMPOSE_PROFILES COMPOSE_ENV_FILES
export MENTOR_UID=10001

case "$suite" in
    dev-real|live|browser-live|s16|eval)
        export MENTOR_UID="$(id -u)"
        if [ "$MENTOR_UID" = 0 ]; then
            echo "Run the live stack as the non-root owner of the credentials." >&2
            exit 1
        fi
        if [ "$suite" = dev-real ]; then
            project=code-mentor
        fi
        files="$files -f compose.live.yml"
        if [ -f .env ]; then env_file=.env; fi
        case "${AUTH:-}" in
            api)
                key=.secrets/openai_api_key
                if [ ! -f "$key" ] || [ ! -s "$key" ] || [ ! -r "$key" ] || [ -L "$key" ]; then
                    echo "Set up .secrets/openai_api_key (mode 0600) for AUTH=api." >&2
                    exit 1
                fi
                provider="-f compose.api-key.yml"
                ;;
            chatgpt)
                if [ ! -f "$HOME/.config/code-mentor/chatgpt.json" ]; then
                    echo "ChatGPT requires a non-root user and a local Code Mentor login." >&2
                    exit 1
                fi
                provider="-f compose.chatgpt.yml"
                ;;
            *) echo "Choose AUTH=api or AUTH=chatgpt explicitly for a live run." >&2; exit 1 ;;
        esac
        ;;
    unit|graph|mock|mcp|demo|list|report) ;;
    *) echo "Unknown suite: $suite" >&2; exit 1 ;;
esac

if [ "$suite" != dev-real ]; then
    files="$files -f compose.e2e.yml"
fi
compose() {
    # Only constant flags are split. Apply credentials after removing the dev data mounts.
    docker compose --env-file "$env_file" -p "$project" $files $provider --profile test "$@"
}

if [ "$suite" = dev-real ]; then
    compose up --build api
    exit
fi

trap 'compose --profile mcp down --volumes --rmi local --remove-orphans' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

check() {
    compose run --rm -T --no-deps "$@"
}

case "$suite" in
    demo)
        check --build tests python -m code_mentor.demo
        ;;
    list)
        check --build tests python -m evals.synthetic list
        ;;
    report)
        case "${RUN:-}" in
            evals/runs/*) ;;
            *) echo "Use RUN=evals/runs/<run>" >&2; exit 1 ;;
        esac
        run=${RUN%/}
        case "${run#evals/runs/}" in
            ""|.*|*/*|*:*) echo "Select a single evaluation run." >&2; exit 1 ;;
        esac
        test -f "$run/manifest.json" && test ! -L "$run" || exit 1
        check --build --user "$(id -u):$(id -g)" -v "$PWD/$run:/app/$run" tests python -m evals.synthetic report "$run"
        ;;
    unit|graph)
        compose build tests
        if [ "$suite" = graph ]; then
            set -- tests/test_scheme_static.py tests/test_wiring_offline.py tests/test_graph_contracts.py
        fi
        check tests python -m pytest -p no:cacheprovider -q -rs \
            --ignore=tests/e2e --ignore=tests/test_real_services_opt_in.py "$@"
        ;;
    mock)
        compose build api tests browser
        compose config --no-path-resolution --format json | check tests python tests/e2e/check_isolation.py
        compose up -d --wait api
        check -e CODE_MENTOR_COMPOSE_E2E=1 tests python -m pytest -p no:cacheprovider -q tests/e2e/test_mock_http.py
        check browser --mock
        ;;
    mcp)
        compose build tests leetcode-mcp
        compose up -d --wait leetcode-mcp
        check -e CODE_MENTOR_MCP_URL=http://leetcode-mcp:3000/mcp -e CODE_MENTOR_MCP_TOOL=search_problems \
            -e CODE_MENTOR_RUN_LIVE_TESTS=1 tests python -m pytest -p no:cacheprovider -q -rs \
            tests/test_real_services_opt_in.py::test_real_mcp_fetches_task
        ;;
    live|eval)
        compose build tests leetcode-mcp
        compose up -d --wait leetcode-mcp
        if [ "$suite" = eval ]; then
            # Only synthetic reports persist; never mount the checkout or a development DB.
            mkdir -p -m 700 evals/runs
            check -v "$PWD/evals/runs:/app/evals/runs" tests python -m evals.synthetic run "$@"
        else
            check -e CODE_MENTOR_RUN_LIVE_TESTS=1 tests python -m pytest -p no:cacheprovider -q -rs --tb=short \
                tests/e2e/test_live_http.py tests/test_real_services_opt_in.py
        fi
        ;;
    browser-live|s16)
        compose build api browser leetcode-mcp
        compose up -d --wait api
        if [ "$suite" = s16 ]; then check browser --s16; else check browser --live; fi
        ;;
esac
