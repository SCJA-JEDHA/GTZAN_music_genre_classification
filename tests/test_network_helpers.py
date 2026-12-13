"""Tests unitaires des helpers réseau de l'app : retry sur 429/5xx et réveil des Spaces."""
import pytest
import requests


class FakeResponse:
    def __init__(self, status_code=200, headers=None, json_data=None):
        self.status_code = status_code
        self.headers = headers or {}
        self._json = json_data or {}

    def json(self):
        return self._json


@pytest.fixture
def no_sleep(app, monkeypatch):
    delays = []
    monkeypatch.setattr(app.time, "sleep", lambda s: delays.append(s))
    return delays


def _post_sequence(app, monkeypatch, responses):
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append(url)
        return responses[min(len(calls) - 1, len(responses) - 1)]

    monkeypatch.setattr(app.requests, "post", fake_post)
    return calls


# ── post_with_retry ─────────────────────────────────────────────────────────
def test_post_with_retry_returns_immediately_on_success(app, monkeypatch, no_sleep):
    calls = _post_sequence(app, monkeypatch, [FakeResponse(200)])
    resp = app.post_with_retry("http://x/predict", {})
    assert resp.status_code == 200
    assert len(calls) == 1 and no_sleep == []


def test_post_with_retry_retries_on_429_then_succeeds(app, monkeypatch, no_sleep):
    calls = _post_sequence(app, monkeypatch, [FakeResponse(429), FakeResponse(429), FakeResponse(200)])
    resp = app.post_with_retry("http://x/predict", {})
    assert resp.status_code == 200
    assert len(calls) == 3
    assert no_sleep == [2, 4]  # backoff exponentiel


def test_post_with_retry_honors_retry_after_header(app, monkeypatch, no_sleep):
    _post_sequence(app, monkeypatch, [FakeResponse(429, headers={"Retry-After": "7"}), FakeResponse(200)])
    app.post_with_retry("http://x/predict", {})
    assert no_sleep == [7]


def test_post_with_retry_caps_delay_at_30s(app, monkeypatch, no_sleep):
    _post_sequence(app, monkeypatch, [FakeResponse(429, headers={"Retry-After": "600"}), FakeResponse(200)])
    app.post_with_retry("http://x/predict", {})
    assert no_sleep == [30]


def test_post_with_retry_gives_up_and_returns_last_response(app, monkeypatch, no_sleep):
    calls = _post_sequence(app, monkeypatch, [FakeResponse(503)])
    resp = app.post_with_retry("http://x/predict", {}, max_retries=2)
    assert resp.status_code == 503
    assert len(calls) == 3


@pytest.mark.parametrize("status", [400, 404, 422, 500])
def test_post_with_retry_does_not_retry_other_errors(app, monkeypatch, no_sleep, status):
    calls = _post_sequence(app, monkeypatch, [FakeResponse(status)])
    assert app.post_with_retry("http://x/predict", {}).status_code == status
    assert len(calls) == 1


def test_call_predict_api_returns_first_prediction(app, monkeypatch, no_sleep):
    import pandas as pd
    resp = FakeResponse(200, json_data={"prediction": ["rock"]})
    resp.raise_for_status = lambda: None
    _post_sequence(app, monkeypatch, [FakeResponse(429), resp])
    df = pd.DataFrame([{"length": 1, "tempo": 120.0}])
    assert app.call_predict_api([df]) == "rock"


def test_call_predict_api_reports_error_instead_of_raising(app, monkeypatch, no_sleep):
    def boom(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(app.requests, "post", boom)
    import pandas as pd
    out = app.call_predict_api([pd.DataFrame([{"length": 1}])])
    assert isinstance(out, str) and out.startswith("Erreur API")


# ── wake_space ──────────────────────────────────────────────────────────────
class _FakeStatus:
    def __init__(self):
        self.updates = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, **kw):
        self.updates.append(kw)


@pytest.fixture
def fake_status(app, monkeypatch):
    """Hors runtime Streamlit, st.sidebar.status() renvoie None : on le remplace par un faux."""
    status = _FakeStatus()

    class _Sidebar:
        @staticmethod
        def status(*a, **k):
            return status

    monkeypatch.setattr(app, "st", type("FakeSt", (), {"sidebar": _Sidebar}))
    return status


def _get_sequence(app, monkeypatch, responses):
    calls = []

    def fake_get(url, timeout=None):
        calls.append(url)
        r = responses[min(len(calls) - 1, len(responses) - 1)]
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(app.requests, "get", fake_get)
    return calls


def test_wake_space_succeeds_once_health_returns_json(app, monkeypatch, no_sleep, fake_status):
    calls = _get_sequence(app, monkeypatch, [
        FakeResponse(503),
        requests.ConnectionError("starting"),
        FakeResponse(200, headers={"content-type": "text/html"}),   # page d'attente HF
        FakeResponse(200, headers={"content-type": "application/json"}),
    ])
    assert app.wake_space("API", "http://space.hf.space") is True
    assert calls[0] == "http://space.hf.space/health"
    assert len(calls) == 4


def test_wake_space_accepts_404_as_running_app(app, monkeypatch, no_sleep, fake_status):
    _get_sequence(app, monkeypatch, [FakeResponse(404)])
    assert app.wake_space("MLflow", "http://mlflow.hf.space/") is True


def test_wake_space_times_out(app, monkeypatch, fake_status):
    clock = iter(range(0, 10_000, 100))
    monkeypatch.setattr(app.time, "time", lambda: next(clock))
    monkeypatch.setattr(app.time, "sleep", lambda s: None)
    _get_sequence(app, monkeypatch, [FakeResponse(429)])
    assert app.wake_space("API", "http://space.hf.space", timeout_s=300) is False
