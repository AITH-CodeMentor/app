"""Local Sign in with ChatGPT client for the OpenAI Responses API."""

import json
import os
import secrets
import tempfile
import threading
import time
import uuid
import webbrowser
from email.utils import parsedate_to_datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx2 as httpx
from authlib.integrations.httpx_client import OAuth2Client
from joserfc import jwt
from joserfc.jwk import KeySet
from langchain_openai import ChatOpenAI

ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
TOKEN_URL = f"{ISSUER}/api/accounts/oauth/token"
REGISTER = "dynamic_agent_client"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPE = f"openid profile email offline_access resource.invoke {PLAN_SCOPE}"
LOGIN = "Выполни python -m code_mentor.chatgpt для входа в ChatGPT."
FILE = Path.home() / ".config" / "code-mentor" / "chatgpt.json"
_lock = threading.Lock()


def _save(record):
    FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=FILE.parent, mode="w", delete=False) as out:
        try:
            json.dump(record, out)
            out.flush()
            os.replace(out.name, FILE)
        finally:
            Path(out.name).unlink(missing_ok=True)


def _load():
    if not FILE.exists():
        return {}
    if FILE.stat().st_mode & 0o077:
        raise RuntimeError(f"Исправь права доступа: chmod 600 {FILE}")
    return json.loads(FILE.read_text())


def _check(token):
    if not token.get("access_token") or not token.get("refresh_token") or not token.get("expires_at"):
        raise RuntimeError(LOGIN)
    if PLAN_SCOPE not in token.get("scope", "").split():
        raise RuntimeError("Разреши использование плана ChatGPT. " + LOGIN)


def access_token():
    with _lock:
        record = _load()
        token = record.get("token", {})
        _check(token)
        if float(token["expires_at"]) <= time.time() + 90:
            try:
                with OAuth2Client(record["client_id"], token=token, timeout=15) as client:
                    renewed = client.refresh_token(TOKEN_URL, resource=RESOURCE)
                token = {**token, **renewed}
                _check(token)
                _save({**record, "token": token})
            except Exception:
                raise RuntimeError("Не удалось обновить авторизацию. " + LOGIN) from None
        return token["access_token"]


def _callback(server, url, state):
    result = {}

    class Callback(BaseHTTPRequestHandler):
        timeout = 5

        def log_message(self, *args):
            pass

        def do_GET(self):
            target = urlsplit(self.path)
            params = parse_qs(target.query)
            if target.path != "/auth/callback" or params.get("state") != [state]:
                self.send_error(400)
                return
            result.update({k: v[0] for k, v in params.items() if len(v) == 1})
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write("Вернись в терминал CodeMentor.".encode())

    server.RequestHandlerClass = Callback
    if not webbrowser.open(url):
        raise RuntimeError("Не удалось открыть браузер на локальном компьютере.")
    deadline = time.monotonic() + 300
    while not result and time.monotonic() < deadline:
        server.timeout = max(0, deadline - time.monotonic())
        server.handle_request()
    if "error" in result or not result.get("code"):
        raise RuntimeError("Вход отменён или истекло время ожидания.")
    return result


def login():
    record = _load()
    if not record:
        record = {"ext_agent_host_id": uuid.uuid4().urn}
        _save(record)
    client_id = record.get("client_id", REGISTER)
    verifier, nonce = secrets.token_urlsafe(64), secrets.token_urlsafe(32)
    hints = (
        {"agent_name_hint": "CodeMentor"}
        if client_id == REGISTER
        else {"id_token_hint": record["token"]["id_token"]}
    )
    with HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as server:
        redirect = f"http://127.0.0.1:{server.server_port}/auth/callback"
        with OAuth2Client(
            client_id, redirect_uri=redirect, scope=SCOPE, code_challenge_method="S256"
        ) as client:
            url, state = client.create_authorization_url(
                f"{ISSUER}/api/accounts/authorize",
                resource=RESOURCE,
                nonce=nonce,
                code_verifier=verifier,
                ext_agent_host_id=record["ext_agent_host_id"],
                **hints,
            )
        result = _callback(server, url, state)
    issued = result.get("client_id", client_id)
    if issued == REGISTER or (client_id != REGISTER and issued != client_id):
        raise RuntimeError("Не удалось подтвердить регистрацию CodeMentor.")
    response_dates = []
    with OAuth2Client(
        issued,
        redirect_uri=redirect,
        timeout=15,
        event_hooks={"response": [lambda r: response_dates.append(r.headers.get("date"))]},
    ) as client:
        token = client.fetch_token(
            TOKEN_URL,
            grant_type="authorization_code",
            code=result["code"],
            code_verifier=verifier,
            resource=RESOURCE,
        )
    _check(token)
    server_time = parsedate_to_datetime(response_dates[-1]).timestamp() if response_dates[-1] else time.time()
    keys = httpx.get(f"{ISSUER}/.well-known/jwks.json", timeout=15).raise_for_status().json()
    claims = jwt.decode(token["id_token"], KeySet.import_key_set(keys), algorithms=["RS256"]).claims
    jwt.JWTClaimsRegistry(
        now=int(server_time),
        leeway=30,
        iss={"essential": True, "value": ISSUER},
        aud={"essential": True, "value": issued},
        sub={"essential": True},
        nonce={"essential": True, "value": nonce},
        exp={"essential": True},
    ).validate(claims)
    if claims["sub"] != record.get("sub", claims["sub"]):
        raise RuntimeError("Не удалось подтвердить учётную запись.")
    _save({**record, "client_id": issued, "sub": claims["sub"], "token": token})


class ChatGPTModel(ChatOpenAI):
    def _get_request_payload(self, *args, **kwargs):
        payload = super()._get_request_payload(*args, **kwargs)
        for item in payload["input"]:
            if item.get("role") == "system":
                item["role"] = "developer"
            if item.get("type") == "function_call":
                item["namespace"] = "mentor"
        if tools := payload.get("tools"):
            payload["tools"] = [
                {"type": "namespace", "name": "mentor", "description": "CodeMentor", "tools": tools}
            ]
        return payload


def chat_model(model):
    _check(_load().get("token", {}))
    return ChatGPTModel(
        model=model,
        base_url=RESOURCE,
        api_key=access_token,
        use_responses_api=True,
        streaming=True,
        store=False,
        timeout=60,
        max_retries=1,
    )


if __name__ == "__main__":
    try:
        login()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit(f"Ошибка входа ({type(exc).__name__}). {LOGIN}") from None
    print("Вход в ChatGPT выполнен.")
