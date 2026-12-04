"""HTTP-level guards of the workbench: Host, Origin, token and body-length checks."""

from __future__ import annotations

import http.client
import socket
import threading
from http.server import ThreadingHTTPServer

import pytest

import main as cli
import web.server as web


@pytest.fixture()
def server(monkeypatch):
    builds = []
    monkeypatch.setattr(web, "rebuild_payload", lambda: builds.append(1) or {"started": True})
    web.configure_build_token("secret-token")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), web.WorkbenchHandler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_port, builds
    httpd.shutdown()
    httpd.server_close()


def request(port, method, path, headers=None, body=b""):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    status = response.status
    response.read()
    connection.close()
    return status


@pytest.mark.parametrize(
    "value, expected",
    [
        ("localhost:8000", "localhost"),
        ("127.0.0.1", "127.0.0.1"),
        ("[::1]:8000", "::1"),
        ("[::1]", "::1"),
        ("::1", "::1"),
        ("http://[::1]:8000", "::1"),
        ("https://evil.example", "evil.example"),
        ("", ""),
    ],
)
def test_hostname_parsing(value, expected):
    assert web._hostname(value) == expected


@pytest.mark.parametrize("host", ["[::1]:8000", "[::1]", "localhost:8000", "127.0.0.1:1"])
def test_loopback_hosts_are_served(server, host):
    port, _ = server
    assert request(port, "GET", "/nope", {"Host": host}) == 404


@pytest.mark.parametrize("host", ["evil.example", "evil.example:80", "[2001:db8::1]:80"])
def test_foreign_hosts_are_rejected(server, host):
    port, _ = server
    assert request(port, "GET", "/nope", {"Host": host}) == 403


def test_build_without_token_is_forbidden(server):
    port, builds = server
    assert request(port, "POST", "/api/build") == 403
    assert request(port, "POST", "/api/build", {"X-Build-Token": "wrong"}) == 403
    assert builds == []


def test_cross_origin_build_is_forbidden_even_with_the_token(server):
    port, builds = server
    headers = {"X-Build-Token": "secret-token", "Origin": "https://evil.example"}
    assert request(port, "POST", "/api/build", headers) == 403
    assert builds == []


def test_cross_origin_query_is_forbidden(server):
    port, _ = server
    headers = {"Origin": "https://evil.example", "Content-Type": "text/plain"}
    assert request(port, "POST", "/api/query", headers, b'{"query": "x"}') == 403


def test_build_with_token_and_local_origin_starts(server):
    port, builds = server
    headers = {"X-Build-Token": "secret-token", "Origin": f"http://localhost:{port}"}
    assert request(port, "POST", "/api/build", headers) == 200
    assert builds == [1]


def test_unconfigured_token_disables_build(server, monkeypatch):
    port, builds = server
    monkeypatch.setattr(web, "_BUILD_TOKEN", "")
    assert request(port, "POST", "/api/build", {"X-Build-Token": ""}) == 403
    assert builds == []


@pytest.mark.parametrize("length", ["-1", "-100", "abc"])
def test_bad_content_length_gets_400_not_a_hang(server, length):
    port, _ = server
    with socket.create_connection(("127.0.0.1", port), timeout=3) as connection:
        head = f"POST /api/query HTTP/1.1\r\nHost: localhost\r\nContent-Length: {length}\r\n\r\n"
        connection.sendall(head.encode())
        reply = connection.recv(200)
    assert reply.startswith(b"HTTP/1.0 400") or reply.startswith(b"HTTP/1.1 400")


def test_oversized_body_gets_413(server):
    port, _ = server
    headers = {"Content-Length": str(web.MAX_BODY_BYTES + 1)}
    with socket.create_connection(("127.0.0.1", port), timeout=3) as connection:
        head = "".join(f"{key}: {value}\r\n" for key, value in headers.items())
        connection.sendall(f"POST /api/query HTTP/1.1\r\nHost: localhost\r\n{head}\r\n".encode())
        assert b" 413 " in connection.recv(200)


@pytest.mark.parametrize("k", ["0", "-3"])
def test_cli_with_non_positive_k_returns_zero_results(k, capsys):
    assert cli.main(["--query", "hockey goalie", "--k", k]) == 0
    assert "0 results" in capsys.readouterr().out
