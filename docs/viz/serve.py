#!/usr/bin/env python3
'''
    Serves the predecoder viewer together with the pipelines built on this
    machine, for when the browser runs somewhere else (e.g. a laptop connected
    to a cluster over SSH or VS Code Remote, which forward the port).

    The viewer lists every folder under the given roots that holds a
    primitives.json, scanning them again on each request, so builds made while
    the server runs show up after a reload. Only primitives.json is served from
    the roots; nothing else under them can be fetched.

    Access: listening on 127.0.0.1 keeps the server off the network, but other
    users logged into the same machine (e.g. a shared cluster login node) can
    still connect to it. So every request needs the random token printed at
    start-up: open the printed URL once and the browser keeps the token in a
    cookie for the rest of the session. Requests naming any host other than
    localhost are refused too, against DNS rebinding from other web pages.

    Usage:
        python docs/viz/serve.py                       # serves arqade/codes
        python docs/viz/serve.py arqade/codes /path/to/other/builds -p 8765

    Without -p it listens on port 8000, or on the next free port if another
    process (on a shared login node, perhaps another user's) holds 8000.

    Then open the URL it prints, http://localhost:<port>/?token=... (forward
    the port first if the server is remote; VS Code does this from its Ports
    panel). A new token is made on each start. Standard library only.
'''
import argparse
import hmac
import ipaddress
import json
import secrets
import sys
import urllib.parse
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VIEWER_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = VIEWER_DIR.parent.parent / "arqade" / "codes"
SERVED_FILES = ("primitives.json",)
DEFAULT_PORT = 8000
# Ports tried from DEFAULT_PORT before letting the system pick one
PORT_TRIES = 20


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def find_builds(roots: list[Path]) -> list[dict]:
    '''
        Every folder under the roots holding a primitives.json, as the
        viewer's build list: a display name and the URL of that file.
    '''
    builds = []
    for i, root in enumerate(roots):
        for build in sorted(root.rglob(SERVED_FILES[0])):
            rel = build.parent.relative_to(root).as_posix()
            if rel == ".":
                rel = ""
            name = rel or root.name
            if len(roots) > 1:
                name = f"{root.name}: {name}"
            base = f"builds/{i}/" + (urllib.parse.quote(rel) + "/" if rel else "")
            builds.append({
                "name": name,
                # Root folder name and path below it (not the absolute path),
                # to match folders dragged into the page
                "folder": f"{root.name}/{rel}" if rel else root.name,
                "file": base + SERVED_FILES[0],
            })
    return builds


def make_handler(roots: list[Path], token: str, cookie: str, check_host: bool):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(VIEWER_DIR), **kwargs)

        def end_headers(self):
            # Rebuilt pipelines must not be served from the browser's cache
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def _host_ok(self) -> bool:
            '''
                The Host header names this machine. A page elsewhere that points
                its own domain at 127.0.0.1 (DNS rebinding) sends its domain.
            '''
            if not check_host:
                return True
            host = urllib.parse.urlsplit("//" + self.headers.get("Host", "")).hostname or ""
            return is_loopback(host)

        def _authorised(self, query: dict) -> bool:
            given = query.get("token", [""])[0]
            if not given:
                jar = SimpleCookie()
                try:
                    jar.load(self.headers.get("Cookie", ""))
                except CookieError:
                    return False
                given = jar[cookie].value if cookie in jar else ""
            return hmac.compare_digest(given.encode(), token.encode())

        def _refuse(self, status: HTTPStatus, why: str):
            body = (f"<!DOCTYPE html><meta charset=utf-8><title>{status.phrase}</title>"
                    f"<p>{why}</p>").encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _gate(self):
            '''
                Checks the host and the token. Returns the request path when the
                request may go on; otherwise answers it and returns None. A
                token given in the URL is moved into a cookie, and the browser
                sent back to the same page without it.
            '''
            url = urllib.parse.urlsplit(self.path)
            if not self._host_ok():
                self._refuse(HTTPStatus.FORBIDDEN, "Open the viewer through localhost.")
                return None
            query = urllib.parse.parse_qs(url.query)
            if not self._authorised(query):
                self._refuse(HTTPStatus.FORBIDDEN,
                             "This viewer needs its access token: open the URL that "
                             "serve.py printed when it started (it ends in ?token=...). "
                             "Each start makes a new token.")
                return None
            if "token" in query:
                rest = urllib.parse.urlencode({k: v for k, v in query.items() if k != "token"},
                                              doseq=True)
                self.send_response(HTTPStatus.SEE_OTHER)
                self.send_header("Set-Cookie",
                                 f"{cookie}={token}; Path=/; HttpOnly; SameSite=Strict")
                self.send_header("Location", url.path + ("?" + rest if rest else ""))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            return url.path

        def do_GET(self):
            path = self._gate()
            if path is None:
                return None
            try:
                if path == "/api/builds":
                    return self._send_json({"roots": [str(r) for r in roots],
                                            "builds": find_builds(roots)})
                if path.startswith("/builds/"):
                    return self._send_build_file(path)
                return super().do_GET()
            except ValueError:
                # e.g. a NUL byte in the path
                return self.send_error(HTTPStatus.NOT_FOUND)

        def do_HEAD(self):
            path = self._gate()
            if path is None:
                return None
            if path == "/api/builds" or path.startswith("/builds/"):
                return self.send_error(HTTPStatus.METHOD_NOT_ALLOWED)
            try:
                return super().do_HEAD()
            except ValueError:
                return self.send_error(HTTPStatus.NOT_FOUND)

        def _send_json(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_build_file(self, path: str):
            parts = urllib.parse.unquote(path).split("/")[2:]  # after "/builds/"
            if len(parts) < 2 or not parts[0].isdigit() or int(parts[0]) >= len(roots) \
                    or parts[-1] not in SERVED_FILES:
                return self.send_error(HTTPStatus.NOT_FOUND)
            root = roots[int(parts[0])]
            target = root.joinpath(*parts[1:]).resolve()
            # Refuse anything that resolves outside its root (.., symlinks)
            if not target.is_relative_to(root) or not target.is_file():
                return self.send_error(HTTPStatus.NOT_FOUND)
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *args):
            pass

    return Handler


def listen(host: str, port: int | None) -> ThreadingHTTPServer:
    '''
        A server bound to `port`, or, if None, to the first free port of
        DEFAULT_PORT and the PORT_TRIES - 1 after it, or else one the system
        picks. The handler is attached once the port, which names the cookie,
        is known.
    '''
    candidates = [port] if port is not None else \
        [*range(DEFAULT_PORT, DEFAULT_PORT + PORT_TRIES), 0]
    for candidate in candidates:
        try:
            return ThreadingHTTPServer((host, candidate), None)
        except OSError as error:
            if port is not None:
                sys.exit(f"[ERROR] cannot listen on port {port} ({error.strerror}); "
                         "pick another with -p, or leave -p out to use a free one")
    sys.exit("[ERROR] found no port to listen on")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="*", type=Path,
                        help=f"folders to look for builds in (default: {DEFAULT_ROOT})")
    parser.add_argument("-p", "--port", type=int, default=None,
                        help=f"port to listen on (default: the first free one from "
                             f"{DEFAULT_PORT}; on a shared login node another user may hold "
                             f"{DEFAULT_PORT})")
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen on (default: 127.0.0.1, this machine only; "
                             "anything else lets other machines reach it, token still needed)")
    args = parser.parse_args()

    roots = [r.resolve() for r in (args.roots or [DEFAULT_ROOT])]
    missing = [str(r) for r in roots if not r.is_dir()]
    if missing:
        sys.exit(f"[ERROR] not a folder: {', '.join(missing)}")

    loopback = is_loopback(args.host)
    if not loopback:
        print(f"[WARNING] listening on {args.host}: other machines can reach this server "
              "(they still need the token). Use the default, 127.0.0.1, with port "
              "forwarding unless you need this.", file=sys.stderr)

    token = secrets.token_urlsafe(24)
    server = listen(args.host, args.port)
    port = server.server_address[1]
    if args.port is None and port != DEFAULT_PORT:
        print(f"[INFO] Port {DEFAULT_PORT} is in use (on a shared machine, perhaps by another "
              f"user); using {port}")
    # Cookies are shared by every port of a host: one name per server
    server.RequestHandlerClass = make_handler(roots, token, f"arqviz_{port}", check_host=loopback)
    print(f"[INFO] Found {len(find_builds(roots))} builds under {', '.join(map(str, roots))}")
    print(f"[INFO] Viewer at http://localhost:{port}/?token={token}\n"
          "       (forward this port if the server is remote; the token keeps other users "
          "of this machine out). Ctrl-C stops it.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
