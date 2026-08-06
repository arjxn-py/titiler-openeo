"""Tests for ExceptionHandler: openEO-spec-compliant error responses.

See https://api.openeo.org/#section/API-Principles/Error-Handling and the
standardized error-code registry at
https://github.com/Open-EO/openeo-api/blob/master/errors.json.
"""

import json
import logging

import pytest
from starlette.requests import Request
from starlette.testclient import TestClient

from titiler.openeo.errors import (
    ExceptionHandler,
    ProcessParameterInvalid,
    ProcessParameterRequired,
)


def _request(origin=None):
    """Build a minimal Request, optionally carrying a browser Origin header."""
    headers = [(b"origin", origin.encode())] if origin else []
    return Request({"type": "http", "method": "GET", "path": "/", "headers": headers})


@pytest.fixture
def handler():
    return ExceptionHandler(logger=logging.getLogger("test"), cors_origins=["*"])


@pytest.fixture
def request_():
    return _request()


def _body(response):
    return json.loads(response.body)


class TestOpenEOExceptionHandler:
    """A specific OpenEOException always yields its own code and status."""

    def test_process_parameter_invalid(self, handler, request_):
        """A bad parameter value/type yields code=ProcessParameterInvalid, status=400."""
        exc = ProcessParameterInvalid(
            "Parameter 'x' in process 'requires_int': expected 'integer' but got 'string'"
        )
        response = handler.openeo_exception_handler(request_, exc)

        assert response.status_code == 400
        assert _body(response) == {
            "code": "ProcessParameterInvalid",
            "message": "Parameter 'x' in process 'requires_int': expected 'integer' but got 'string'",
        }

    def test_process_parameter_required(self, handler, request_):
        """A missing required parameter yields code=ProcessParameterRequired, status=400."""
        exc = ProcessParameterRequired("bbox")
        response = handler.openeo_exception_handler(request_, exc)

        assert response.status_code == 400
        body = _body(response)
        assert body["code"] == "ProcessParameterRequired"
        assert "bbox" in body["message"]


class TestGeneralExceptionHandler:
    """The catch-all is a safety net for exceptions not raised as OpenEOException."""

    def test_bare_value_error_is_client_error(self, handler, request_):
        """A ValueError not yet raised as an OpenEOException still reports 400."""
        response = handler.general_exception_handler(request_, ValueError("bad value"))

        assert response.status_code == 400
        assert _body(response) == {"code": "InvalidRequest", "message": "bad value"}

    def test_bare_type_error_is_client_error(self, handler, request_):
        """A TypeError that slipped through unwrapped still reports 400, not 500."""
        response = handler.general_exception_handler(request_, TypeError("bad type"))

        assert response.status_code == 400
        assert _body(response) == {"code": "InvalidRequest", "message": "bad type"}

    def test_genuine_internal_error_uses_standardized_code(self, handler, request_):
        """A real server fault uses the registered `Internal` code, not a proprietary one."""
        response = handler.general_exception_handler(
            request_, RuntimeError("disk full")
        )

        assert response.status_code == 500
        body = _body(response)
        assert body["code"] == "Internal"
        assert body["message"] == "Server error: disk full"


class TestErrorResponseCORS:
    """Error responses must carry CORS headers, or browsers surface only "NetworkError".

    The handler registered against bare ``Exception`` runs in Starlette's
    ``ServerErrorMiddleware``, outside ``CORSMiddleware``, so it never picks
    up the middleware's headers.
    """

    def test_wildcard_config_allows_any_origin(self):
        """With cors_origins=['*'] the error response is readable cross-origin."""
        handler = ExceptionHandler(logger=logging.getLogger("test"), cors_origins=["*"])
        response = handler.general_exception_handler(
            _request(origin="https://apps.example"), RuntimeError("disk full")
        )

        assert response.status_code == 500
        assert response.headers["access-control-allow-origin"] == "*"

    def test_wildcard_with_credentials_uses_explicit_origin(self):
        """`*` is illegal alongside credentials, so the origin is named explicitly.

        This is the branch CORSMiddleware takes for successful responses; the
        error path must not answer `*` where the middleware would not.
        """
        handler = ExceptionHandler(
            logger=logging.getLogger("test"),
            cors_origins=["*"],
            cors_allow_credentials=True,
        )
        response = handler.general_exception_handler(
            _request(origin="https://apps.example"), RuntimeError("disk full")
        )

        assert response.headers["access-control-allow-origin"] == "https://apps.example"
        assert response.headers["access-control-allow-credentials"] == "true"
        assert response.headers["vary"] == "Origin"

    def test_configured_origin_is_reflected(self):
        """An allowed origin is echoed back, with Vary so caches stay correct."""
        handler = ExceptionHandler(
            logger=logging.getLogger("test"),
            cors_origins=["https://trusted.example"],
        )
        response = handler.general_exception_handler(
            _request(origin="https://trusted.example"), RuntimeError("disk full")
        )

        assert (
            response.headers["access-control-allow-origin"] == "https://trusted.example"
        )
        assert response.headers["vary"] == "Origin"

    def test_disallowed_origin_gets_no_cors_headers(self):
        """A restricted allowlist is not widened on the error path."""
        handler = ExceptionHandler(
            logger=logging.getLogger("test"),
            cors_origins=["https://trusted.example"],
        )
        response = handler.general_exception_handler(
            _request(origin="https://evil.example"), RuntimeError("disk full")
        )

        assert response.status_code == 500
        assert "access-control-allow-origin" not in response.headers

    def test_non_browser_request_gets_no_cors_headers(self):
        """A request without an Origin header needs no CORS headers at all."""
        handler = ExceptionHandler(logger=logging.getLogger("test"), cors_origins=["*"])
        response = handler.general_exception_handler(
            _request(), RuntimeError("disk full")
        )

        assert "access-control-allow-origin" not in response.headers


class TestErrorResponseCORSThroughTheApp:
    """The regression itself, through the real middleware stack.

    The unit tests above exercise the header builder; only a request through
    the assembled app proves that an unhandled exception - which Starlette
    serves from ServerErrorMiddleware, outside CORSMiddleware - comes back
    with the same CORS headers a successful response would have carried.
    """

    @staticmethod
    def _client(monkeypatch, tmp_path):
        store = tmp_path / "services.json"
        store.write_text(json.dumps({"services": {}, "udp_definitions": {}}))
        monkeypatch.setenv("TITILER_OPENEO_STAC_API_URL", "https://stac.eoapi.dev")
        monkeypatch.setenv("TITILER_OPENEO_STORE_URL", str(store))

        from titiler.openeo.main import create_app

        app = create_app()

        @app.get("/_raises_for_test")
        def _raises():
            raise RuntimeError("kaboom")

        return TestClient(app, raise_server_exceptions=False)

    def test_unhandled_error_carries_the_same_origin_as_a_success(
        self, monkeypatch, tmp_path
    ):
        """A 500 is as readable to a browser as a 200 from the same origin."""
        client = self._client(monkeypatch, tmp_path)
        headers = {"Origin": "https://apps.example"}

        ok = client.get("/", headers=headers)
        err = client.get("/_raises_for_test", headers=headers)

        assert ok.status_code == 200
        assert err.status_code == 500
        assert "access-control-allow-origin" in err.headers
        assert (
            err.headers["access-control-allow-origin"]
            == ok.headers["access-control-allow-origin"]
        )

    def test_unhandled_error_still_returns_the_openeo_error_body(
        self, monkeypatch, tmp_path
    ):
        """The body a browser can now actually read."""
        client = self._client(monkeypatch, tmp_path)
        err = client.get(
            "/_raises_for_test", headers={"Origin": "https://apps.example"}
        )

        assert err.json()["code"] == "Internal"
