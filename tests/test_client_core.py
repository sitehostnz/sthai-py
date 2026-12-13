"""Client construction and transport: URLs, headers, health, models, errors."""

from typing import Any

import pytest

from sthai.client import Client
from sthai.const import SESSION_PIN_HEADER
from sthai.exceptions import ClientError, InputError
from sthai.structs.models import ModelCard

from conftest import MockBackend


def test_missing_api_key_raises() -> None:
    with pytest.raises(InputError, match="api_key"):
        Client(api_key="")


def test_https_url_by_default(backend: MockBackend, client: Client) -> None:
    backend.register("health")
    client.healthy()
    assert backend.last_call.url == "https://ai.sitehost.nz/health"


def test_insecure_url(backend: MockBackend) -> None:
    backend.register("health")
    insecure = Client(api_key="test-key", secure=False)
    insecure.healthy()
    assert backend.last_call.url == "http://ai.sitehost.nz/health"


def test_endpoint_path_normalization(client: Client) -> None:
    assert client._endpoint_url("health") == client._endpoint_url("/health")


def test_authorization_header_sent(backend: MockBackend, client: Client) -> None:
    backend.register("health")
    client.healthy()
    assert backend.last_call.headers["Authorization"] == "Bearer test-key"


def test_no_session_pin_by_default(backend: MockBackend, client: Client) -> None:
    backend.register("health")
    client.healthy()
    assert SESSION_PIN_HEADER not in backend.last_call.headers


def test_explicit_session_pin_header(backend: MockBackend) -> None:
    backend.register("health")
    pinned = Client(api_key="test-key", session_pin="my-pin")
    pinned.healthy()
    assert backend.last_call.headers[SESSION_PIN_HEADER] == "my-pin"


def test_auto_session_generates_pin(backend: MockBackend) -> None:
    backend.register("health")
    pinned = Client(api_key="test-key", auto_session=True)
    pinned.healthy()
    pin = backend.last_call.headers[SESSION_PIN_HEADER]
    assert len(pin) == 48
    int(pin, 16)  # hex-encoded token


def test_session_pin_accessors(backend: MockBackend, client: Client) -> None:
    backend.register("health")
    assert client.session_pin() is None
    client.set_session_pin("my-pin")
    assert client.session_pin() == "my-pin"
    client.healthy()
    assert backend.last_call.headers[SESSION_PIN_HEADER] == "my-pin"
    client.set_session_pin(None)
    assert client.session_pin() is None
    client.healthy()
    assert SESSION_PIN_HEADER not in backend.last_call.headers


def test_auto_session_pin_readable(backend: MockBackend) -> None:
    pinned = Client(api_key="test-key", auto_session=True)
    pin = pinned.session_pin()
    assert pin is not None
    assert len(pin) == 48
    int(pin, 16)  # hex-encoded token


def test_new_session_switches_pin(backend: MockBackend) -> None:
    backend.register("health")
    pinned = Client(api_key="test-key", session_pin="old-pin")
    pin = pinned.new_session()
    assert len(pin) == 48
    int(pin, 16)  # hex-encoded token
    assert pin != "old-pin"
    assert pinned.session_pin() == pin
    pinned.healthy()
    assert backend.last_call.headers[SESSION_PIN_HEADER] == pin


def test_default_timeouts_sent(backend: MockBackend, client: Client) -> None:
    backend.register("health")
    assert client.timeout() == 120.0
    assert client.connect_timeout() == 10.0
    client.healthy()
    timeout = backend.last_timeout
    assert timeout.total == 120.0
    assert timeout.connect_timeout == 10.0


def test_custom_timeouts_sent(backend: MockBackend) -> None:
    backend.register("health")
    custom = Client(api_key="test-key", timeout=300, connect_timeout=2.5)
    assert custom.timeout() == 300.0
    assert custom.connect_timeout() == 2.5
    custom.healthy()
    timeout = backend.last_timeout
    assert timeout.total == 300.0
    assert timeout.connect_timeout == 2.5


def test_timeout_setters_apply_to_next_request(
    backend: MockBackend, client: Client
) -> None:
    backend.register("health")
    client.set_timeout(600)
    client.set_connect_timeout(0.5)
    assert client.timeout() == 600.0
    assert client.connect_timeout() == 0.5
    client.healthy()
    timeout = backend.last_timeout
    assert timeout.total == 600.0
    assert timeout.connect_timeout == 0.5


@pytest.mark.parametrize(
    "seconds", [0, -1, float("nan"), float("inf"), 1e10, True, "30"]
)
def test_invalid_timeout_raises(seconds: Any, client: Client) -> None:
    with pytest.raises(InputError, match="timeout"):
        Client(api_key="test-key", timeout=seconds)
    with pytest.raises(InputError, match="connect_timeout"):
        Client(api_key="test-key", connect_timeout=seconds)
    with pytest.raises(InputError, match="timeout"):
        client.set_timeout(seconds)
    with pytest.raises(InputError, match="connect_timeout"):
        client.set_connect_timeout(seconds)
    assert client.timeout() == 120.0
    assert client.connect_timeout() == 10.0


def test_healthy_true_on_200(backend: MockBackend, client: Client) -> None:
    backend.register("health")
    assert client.healthy() is True


def test_healthy_false_on_500(backend: MockBackend, client: Client) -> None:
    backend.respond("GET", "/health", {"status": "down"}, status_code=500)
    assert client.healthy() is False


def test_models_returns_model_cards(backend: MockBackend, client: Client) -> None:
    fixture = backend.register("models")
    models = client.models()
    assert all(isinstance(card, ModelCard) for card in models)
    assert [card.id for card in models] == [
        entry["id"] for entry in fixture["response"]["data"]
    ]


def test_http_error_raised_on_bad_model(backend: MockBackend, client: Client) -> None:
    backend.register("error_bad_model")
    with pytest.raises(ClientError, match="model not found") as exc_info:
        client.chat("hello", model="does-not-exist", use_history=False)
    assert exc_info.value.status_code == 404
    assert exc_info.value.server_message == "model not found"
    assert exc_info.value.error_type == "invalid_request_error"
