import json
import time
from email.utils import formatdate
from urllib.parse import parse_qs, urlsplit

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from code_mentor.agent import get_user_profile
from code_mentor.service import real_mentor

chatgpt = pytest.importorskip("code_mentor.chatgpt")


@pytest.fixture(autouse=True)
def isolate_login(tmp_path, monkeypatch):
    monkeypatch.setattr(chatgpt, "FILE", tmp_path / "chatgpt.json")
    monkeypatch.setenv("CODE_MENTOR_AUTH", "chatgpt")
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:8098/v1")


def test_missing_sign_in_never_uses_another_provider():
    with pytest.raises(RuntimeError, match="code_mentor.chatgpt"):
        real_mentor()


@pytest.mark.parametrize("wrong_nonce", [False, True])
def test_oauth_callback_uses_server_clock_and_validates_nonce(monkeypatch, wrong_nonce):
    from joserfc import jwt
    from joserfc.jwk import RSAKey

    httpx = chatgpt.httpx
    key = RSAKey.generate_key(parameters={"kid": "test"})
    now = int(time.time()) + 8 * 3600
    requested = {}

    def callback(server, url, state):
        requested.update(parse_qs(urlsplit(url).query))
        assert requested["state"] == [state]
        assert requested["code_challenge_method"] == ["S256"]
        assert requested["client_id"] == ["dynamic_agent_client"]
        assert requested["redirect_uri"] == [f"http://127.0.0.1:{server.server_port}/auth/callback"]
        return {"client_id": "issued", "code": "test-code"}

    def exchange(self, request):
        data = parse_qs(request.read().decode())
        assert str(request.url) == chatgpt.TOKEN_URL
        assert data["client_id"] == ["issued"]
        assert data["code_verifier"] and data["redirect_uri"] == requested["redirect_uri"]
        token = jwt.encode(
            {"alg": "RS256", "kid": "test"},
            {
                "iss": chatgpt.ISSUER,
                "sub": "student",
                "aud": "issued",
                "exp": now + 300,
                "iat": now,
                "nonce": "wrong" if wrong_nonce else requested["nonce"][0],
            },
            key,
        )
        return httpx.Response(
            200,
            headers={"date": formatdate(now, usegmt=True)},
            json={
                "id_token": token,
                "access_token": "fixture",
                "refresh_token": "rotate",
                "expires_in": 3600,
                "scope": chatgpt.SCOPE,
            },
        )

    monkeypatch.setattr(chatgpt, "_callback", callback)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", exchange)
    monkeypatch.setattr(
        chatgpt.httpx,
        "get",
        lambda url, **kw: httpx.Response(
            200, request=httpx.Request("GET", url), json={"keys": [key.as_dict(private=False)]}
        ),
    )
    if wrong_nonce:
        from joserfc.errors import InvalidClaimError

        with pytest.raises(InvalidClaimError):
            chatgpt.login()
        assert "token" not in chatgpt._load()
        return
    chatgpt.login()
    assert chatgpt.access_token() == "fixture"
    assert chatgpt.FILE.stat().st_mode & 0o777 == 0o600


def test_refresh_rotates_credentials_once_and_uses_subscription_transport(monkeypatch):
    httpx = chatgpt.httpx
    chatgpt._save(
        {
            "client_id": "issued",
            "token": {
                "scope": chatgpt.SCOPE,
                "access_token": "old",
                "refresh_token": "rotate",
                "expires_at": 1,
            },
        }
    )
    calls = []

    def transport(self, request):
        calls.append(str(request.url))
        assert str(request.url) == chatgpt.TOKEN_URL
        assert parse_qs(request.read().decode())["refresh_token"] == ["rotate"]
        return httpx.Response(
            200,
            json={
                "access_token": "new",
                "refresh_token": "next",
                "expires_in": 3600,
                "scope": chatgpt.SCOPE,
            },
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", transport)
    assert chatgpt.access_token() == chatgpt.access_token() == "new"
    assert len(calls) == 1
    assert json.loads(chatgpt.FILE.read_text())["token"]["refresh_token"] == "next"
    model = real_mentor().model
    assert str(model.root_client.base_url) == "https://api.openai.com/v1/"
    payload = model._get_request_payload(
        [SystemMessage("Tutor"), HumanMessage("Профиль")], **model.bind_tools([get_user_profile]).kwargs
    )
    assert payload["stream"] is True and payload["store"] is False
    assert payload["input"][0]["role"] == "developer"
    assert payload["tools"][0]["type"] == "namespace"
    assert payload["tools"][0]["tools"][0]["name"] == "get_user_profile"
