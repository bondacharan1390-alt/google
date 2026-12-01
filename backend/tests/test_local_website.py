import json
from http.client import HTTPConnection
from threading import Thread

import pytest

from app.server import ApiApplication, ServerSettings


@pytest.fixture
def local_website():
    server = ApiApplication(settings=ServerSettings(port=0)).make_server(web=True)
    worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    worker.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        worker.join()
        server.server_close()


def request(port, path, *, headers=None, payload=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(
            "POST" if payload is not None else "GET", path,
            body=json.dumps(payload) if payload is not None else None, headers=headers or {},
        )
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def assert_status(response, expected):
    status, _, body = response
    assert status == expected
    return json.loads(body)


def test_local_assets_and_browser_session(local_website):
    port = local_website
    status, headers, page = request(port, "/")
    assert status == 200 and b"CHARAN AI" in page
    assert "HttpOnly" in headers["Set-Cookie"]
    assert "SameSite=Strict" in headers["Set-Cookie"]
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    cookie = headers["Set-Cookie"].split(";")[0]
    for asset in ["/assets/styles.css", "/assets/app.js"]:
        status, _, content = request(port, asset)
        assert status == 200 and cookie.encode() not in content
    assert_status(request(port, "/api/v1/store", headers={"Cookie": cookie}), 401)
    assert_status(request(port, "/", headers={"Host": f"other.example:{port}"}), 400)
    assert_status(request(port, "/api/v1/store", headers={
        "Cookie": cookie, "X-Charan-Web": "1", "Origin": "http://other.example",
    }), 401)


def test_local_shop_reads_and_confirms_in_memory_order(local_website):
    port = local_website
    _, headers, _ = request(port, "/")
    browser = {
        "Cookie": headers["Set-Cookie"].split(";")[0],
        "X-Charan-Web": "1",
        "Origin": f"http://127.0.0.1:{port}",
    }
    products = assert_status(request(port, "/api/v1/products/search?q=Samsung", headers=browser), 200)
    sku = products["data"]["products"][0]["sku"]
    lookup = f"/api/v1/inventory/{sku}"
    initial = assert_status(request(port, lookup, headers=browser), 200)["data"]["quantity"]
    items = [{"sku": sku, "quantity": 1}]
    unverified = {key: value for key, value in browser.items() if key != "Origin"}
    assert_status(request(port, "/api/v1/cart", headers=unverified, payload={"items": items}), 401)
    assert_status(request(port, "/api/v1/cart", headers=browser, payload={"items": items}), 201)
    context = {"conversation_id": "website-test", "idempotency_key": "website-order"}
    prepare = assert_status(request(port, "/api/v1/orders/prepare", headers=browser, payload={
        **context, "items": items,
    }), 200)
    assert prepare["requires_confirmation"]
    confirmation = {**context, "confirmation_id": prepare["data"]["confirmation_id"]}
    assert_status(request(port, "/api/v1/orders/commit", headers=browser, payload=confirmation), 409)
    assert assert_status(request(port, lookup, headers=browser), 200)["data"]["quantity"] == initial
    receipt = assert_status(request(port, "/api/v1/orders/commit", headers=browser, payload={
        **confirmation, "confirm": True,
    }), 200)
    assert receipt["status"] == "COMMITTED"
    assert assert_status(request(port, lookup, headers=browser), 200)["data"]["quantity"] == initial - 1
    order = assert_status(request(port, f"/api/v1/orders/{receipt['data']['id']}", headers=browser), 200)
    assert order["data"]["id"] == receipt["data"]["id"]
