"""Local-only CHARAN AI Phase 6 HTTP API using Python's standard library."""

from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import uuid
from http.cookies import CookieError, SimpleCookie
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from pydantic import ValidationError

from app.retail_backend import RetailBackendError, RetailSwarmGateway, SearchRequest
from app.swarm.contracts import Principal, PrincipalRole
from app.transaction_backend import TransactionError, TransactionSwarmGateway

WEB_ROOT = Path(__file__).parent / "web"
WEB_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/assets/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/assets/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


class ServerSettings:
    def __init__(self, host: str = "127.0.0.1", port: int = 8000, auth_token: str | None = None, allowed_origins: tuple[str, ...] = ("http://localhost:3000", "http://127.0.0.1:3000")) -> None:
        self.host, self.port, self.auth_token, self.allowed_origins = host, port, auth_token, allowed_origins

    @classmethod
    def from_environment(cls) -> "ServerSettings":
        origins = tuple(origin.strip() for origin in os.getenv("CHARAN_ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",") if origin.strip())
        return cls(
            host=os.getenv("CHARAN_HOST", "127.0.0.1"),
            port=int(os.getenv("CHARAN_PORT", "8000")),
            auth_token=os.getenv("CHARAN_LOCAL_AUTH_TOKEN"),
            allowed_origins=origins,
        )


class Authenticator:
    def __init__(self, token: str | None, principal: Principal | None = None) -> None:
        self.token = token
        self.principal = principal or Principal(user_id="local-customer", role=PrincipalRole.CUSTOMER)

    def authenticate(self, header: str | None) -> Principal:
        if not self.token:
            raise ApiError("AUTH_NOT_CONFIGURED", "Authentication is not configured.", HTTPStatus.SERVICE_UNAVAILABLE)
        if not header or not header.startswith("Bearer ") or not hmac.compare_digest(header[7:], self.token):
            raise ApiError("UNAUTHORIZED", "Authentication is required.", HTTPStatus.UNAUTHORIZED)
        return self.principal


class ApiError(RuntimeError):
    def __init__(self, code: str, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


class ApiApplication:
    def __init__(self, *, settings: ServerSettings | None = None, gateway: RetailSwarmGateway | None = None, authenticator: Authenticator | None = None, transactions: TransactionSwarmGateway | None = None) -> None:
        self.settings = settings or ServerSettings.from_environment()
        self.gateway = gateway or RetailSwarmGateway()
        self.authenticator = authenticator or Authenticator(self.settings.auth_token)
        self.transactions = transactions or TransactionSwarmGateway()

    def make_server(self, port: int | None = None, *, web: bool = False) -> ThreadingHTTPServer:
        app = self
        if web and self.settings.host != "127.0.0.1":
            raise ValueError("The local website must bind to 127.0.0.1.")
        web_token = secrets.token_urlsafe(32) if web else None

        class Handler(BaseHTTPRequestHandler):
            server_version = "CHARAN-Local/0.1"

            def log_message(self, format: str, *args: object) -> None:
                # Avoid default access logging of authorization headers or payloads.
                return

            def _write(self, status: HTTPStatus, body: dict[str, object]) -> None:
                encoded = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                origin = self.headers.get("Origin")
                if origin in app.settings.allowed_origins:
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Vary", "Origin")
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def _error(self, error: ApiError, request_id: str) -> None:
                self._write(error.status, {"error": {"code": error.code, "message": error.message, "request_id": request_id}})

            def _web_origin(self) -> str:
                host = self.headers.get("Host")
                port = self.server.server_port
                if host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                    raise ApiError("INVALID_HOST", "Use the localhost address printed by the server.")
                return f"http://{host}"

            def _principal(self) -> Principal:
                authorization = self.headers.get("Authorization")
                if web_token and authorization is None:
                    origin = self._web_origin()
                    request_origin = self.headers.get("Origin")
                    cookies = SimpleCookie()
                    try:
                        cookies.load(self.headers.get("Cookie", ""))
                    except CookieError:
                        cookies.clear()
                    session = cookies.get("charan_local_session")
                    if (
                        self.headers.get("X-Charan-Web") == "1"
                        and request_origin in {None, origin}
                        and (self.command != "POST" or request_origin == origin)
                        and session is not None
                        and hmac.compare_digest(session.value.encode(), web_token.encode())
                    ):
                        return app.authenticator.principal
                    raise ApiError("UNAUTHORIZED", "Open the local website to start a session.", HTTPStatus.UNAUTHORIZED)
                return app.authenticator.authenticate(authorization)

            def _serve_asset(self, path: str) -> None:
                self._web_origin()
                filename, content_type = WEB_ASSETS[path]
                content = (WEB_ROOT / filename).read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
                if path == "/":
                    self.send_header("Set-Cookie", f"charan_local_session={web_token}; HttpOnly; SameSite=Strict; Path=/api/v1/")
                self.end_headers()
                self.wfile.write(content)

            def _read_json(self) -> dict[str, object]:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 <= length <= 64 * 1024:
                        raise ApiError("INVALID_REQUEST", "Request body exceeds the allowed size.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                    value = json.loads(self.rfile.read(length) or b"{}")
                except (ValueError, json.JSONDecodeError) as exc:
                    raise ApiError("INVALID_REQUEST", "Request body must be valid JSON.") from exc
                if not isinstance(value, dict):
                    raise ApiError("INVALID_REQUEST", "Request body must be a JSON object.")
                return value

            def do_OPTIONS(self) -> None:
                origin = self.headers.get("Origin")
                self.send_response(HTTPStatus.NO_CONTENT)
                if origin in app.settings.allowed_origins:
                    self.send_header("Access-Control-Allow-Origin", origin)
                    self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
                    self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
                    self.send_header("Vary", "Origin")
                self.end_headers()

            def do_GET(self) -> None:
                request_id = str(uuid.uuid4())
                try:
                    parsed = urlparse(self.path)
                    if web_token and parsed.path in WEB_ASSETS:
                        self._serve_asset(parsed.path)
                        return
                    if parsed.path == "/health":
                        self._write(HTTPStatus.OK, {"status": "ok", "service": "charan-ai-backend", "phase": 6, "data_source": "TEST_FIXTURE"})
                        return
                    principal = self._principal()
                    query = {key: values[-1] for key, values in parse_qs(parsed.query).items() if values}
                    if parsed.path == "/api/v1/products/search":
                        request = SearchRequest.model_validate(query)
                        self._write(HTTPStatus.OK, dict(_run(app.gateway.search(principal, request))))
                        return
                    if parsed.path.startswith("/api/v1/products/"):
                        sku = parsed.path.rsplit("/", 1)[-1]
                        if not sku or len(sku) > 64:
                            raise ApiError("INVALID_REQUEST", "sku is invalid.")
                        self._write(HTTPStatus.OK, dict(_run(app.gateway.details(principal, sku))))
                        return
                    if parsed.path.startswith("/api/v1/inventory/"):
                        sku = parsed.path.rsplit("/", 1)[-1]
                        if web_token:
                            inventory = app.transactions.service.get_inventory(sku)
                            self._write(HTTPStatus.OK, {"data_source": inventory["data_source"], "data": inventory})
                        else:
                            self._write(HTTPStatus.OK, {"data_source": "TEST_FIXTURE", "data": app.gateway.inventory(principal, sku)})
                        return
                    if parsed.path == "/api/v1/store":
                        self._write(HTTPStatus.OK, {"data_source": "TEST_FIXTURE", "data": app.gateway.store(principal)})
                        return
                    if parsed.path.startswith("/api/v1/orders/"):
                        order_id = parsed.path.rsplit("/", 1)[-1]
                        if not order_id or len(order_id) > 80:
                            raise ApiError("INVALID_REQUEST", "order_id is invalid.")
                        self._write(HTTPStatus.OK, {"data_source": "IN_MEMORY_PHASE7", "data": app.transactions.service.get_order(order_id, principal)})
                        return
                    raise ApiError("NOT_FOUND", "Endpoint not found.", HTTPStatus.NOT_FOUND)
                except ValidationError:
                    self._error(ApiError("INVALID_REQUEST", "Request validation failed."), request_id)
                except ApiError as error:
                    self._error(error, request_id)
                except RetailBackendError as error:
                    self._error(ApiError(error.code, error.message, HTTPStatus.NOT_FOUND), request_id)
                except TransactionError as error:
                    status = HTTPStatus.CONFLICT if error.code in {"INSUFFICIENT_STOCK", "IDEMPOTENCY_MISMATCH", "EXPLICIT_CONFIRMATION_REQUIRED"} else HTTPStatus.BAD_REQUEST
                    self._error(ApiError(error.code, error.message, status), request_id)
                except Exception:
                    self._error(ApiError("INTERNAL_ERROR", "The request could not be completed.", HTTPStatus.INTERNAL_SERVER_ERROR), request_id)

            def do_POST(self) -> None:
                request_id = str(uuid.uuid4())
                try:
                    parsed = urlparse(self.path)
                    body = self._read_json()
                    principal = self._principal()
                    if parsed.path == "/api/v1/cart":
                        cart = app.transactions.service.create_cart(body, principal)
                        self._write(HTTPStatus.CREATED, {"data_source": "IN_MEMORY_PHASE7", "data": cart.model_dump(mode="json")})
                        return
                    if parsed.path in {"/api/v1/orders/prepare", "/api/v1/reservations/prepare"}:
                        conversation_id = body.get("conversation_id")
                        idempotency_key = body.get("idempotency_key")
                        items = body.get("items")
                        if not isinstance(conversation_id, str) or not conversation_id.strip() or not isinstance(idempotency_key, str) or not idempotency_key.strip() or not isinstance(items, list):
                            raise ApiError("INVALID_REQUEST", "conversation_id, idempotency_key, and items are required.")
                        action_type = "RESERVATION" if parsed.path.startswith("/api/v1/reservations") else "ORDER"
                        data = _run(app.transactions.prepare(principal, conversation_id, items, idempotency_key, action_type))
                        self._write(HTTPStatus.OK, dict(data))
                        return
                    if parsed.path in {"/api/v1/orders/commit", "/api/v1/reservations/commit"}:
                        if body.get("confirm") is not True:
                            raise ApiError("EXPLICIT_CONFIRMATION_REQUIRED", "Set confirm=true to execute the approved transaction.", HTTPStatus.CONFLICT)
                        conversation_id = body.get("conversation_id")
                        confirmation_id = body.get("confirmation_id")
                        idempotency_key = body.get("idempotency_key")
                        if not all(isinstance(value, str) and value.strip() for value in (conversation_id, confirmation_id, idempotency_key)):
                            raise ApiError("INVALID_REQUEST", "conversation_id, confirmation_id, and idempotency_key are required.")
                        data = _run(app.transactions.commit(principal, conversation_id, confirmation_id, idempotency_key))
                        self._write(HTTPStatus.OK, dict(data))
                        return
                    raise ApiError("NOT_FOUND", "Endpoint not found.", HTTPStatus.NOT_FOUND)
                except ValidationError:
                    self._error(ApiError("INVALID_REQUEST", "Request validation failed."), request_id)
                except ApiError as error:
                    self._error(error, request_id)
                except TransactionError as error:
                    status = HTTPStatus.CONFLICT if error.code in {"INSUFFICIENT_STOCK", "IDEMPOTENCY_MISMATCH", "EXPLICIT_CONFIRMATION_REQUIRED"} else HTTPStatus.BAD_REQUEST
                    self._error(ApiError(error.code, error.message, status), request_id)
                except Exception:
                    self._error(ApiError("INTERNAL_ERROR", "The request could not be completed.", HTTPStatus.INTERNAL_SERVER_ERROR), request_id)

        return ThreadingHTTPServer((self.settings.host, port if port is not None else self.settings.port), Handler)


def _run(awaitable):
    import asyncio

    return asyncio.run(awaitable)


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the CHARAN AI local server.")
    parser.add_argument("--web", action="store_true", help="Serve the loopback-only browser demo.")
    parser.add_argument("--port", type=int, help="Override CHARAN_PORT for this run.")
    args = parser.parse_args()
    settings = ServerSettings.from_environment()
    if not settings.auth_token and not args.web:
        print("CHARAN_LOCAL_AUTH_TOKEN must be set before starting the local server.")
        return 2
    try:
        server = ApiApplication(settings=settings).make_server(port=args.port, web=args.web)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Could not start CHARAN AI: {error}\n")
    print(f"CHARAN AI listening at http://{settings.host}:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
