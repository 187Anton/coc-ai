"""Loopback-only layout editor. External requests are restricted to public TH19 images."""
import argparse
import base64
import json
import re
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
HOST = "clash-bases.com"
PAGE = re.compile(r"/base/[a-zA-Z0-9_-]+-([a-f0-9]{16})/?")
IMAGE = re.compile(r"/uploads/bases/th19/base_([a-f0-9]{16})_([0-9]+)(?:_lg|_sm)?\.(?:webp|jpg)")
STATIC = {"/editor/" + name: HERE / name for name in (
    "index.html", "recognize.js", "tile-model.js", "defense-model.js", "link-import.js"
)}
STATIC["/drafts/vorlagen.js"] = HERE.parent / "drafts" / "vorlagen.js"


if __package__:
    from .open_layout import GAME, GALLERY, catalog, fetch, lookup
else:
    from open_layout import GAME, GALLERY, catalog, fetch, lookup


def import_base(url):
    parsed = urlsplit(url.strip())
    if parsed.hostname in (GAME, GALLERY):
        return lookup(url)
    if parsed.scheme != "https" or parsed.netloc.lower() not in (HOST, "www." + HOST):
        raise ValueError("Bitte einen OpenLayout-Link oder eine unterstützte RH19-Seite einfügen.")
    page, direct = PAGE.fullmatch(parsed.path), IMAGE.fullmatch(parsed.path)
    if page:
        ident = page[1]
        html = fetch(parsed.path, 2_000_000).decode("utf-8", "replace").replace(r"\/", "/")
        # Only the owner's full-size gallery, never thumbnails, ads or other bases.
        pattern = rf"/uploads/bases/th19/base_{ident}_([0-9]{{1,2}})\.(?:webp|jpg)"
        indices = sorted(set(re.findall(pattern, html)), key=int)[:2]
        if not indices or indices[0] != "0":
            raise ValueError("Keine passenden RH19-Bilder gefunden. Bitte den direkten Bildlink versuchen.")
    elif direct:
        ident, index = direct.groups()
        indices = [index]
    else:
        raise ValueError("Bitte eine einzelne RH19-Basisseite oder deren Bildlink einfügen.")
    images = []
    for index in indices:
        for ext, mime in (("webp", "webp"), ("jpg", "jpeg")):
            path = f"/uploads/bases/th19/base_{ident}_{index}.{ext}"
            try:
                data = fetch(path, 8_000_000)
            except ValueError:
                continue
            if (ext == "webp" and data[:4] == b"RIFF" and data[8:12] == b"WEBP") or (
                    ext == "jpg" and data.startswith(b"\xff\xd8\xff")):
                images.append("data:image/" + mime + ";base64," + base64.b64encode(data).decode())
                break
        if not images:
            raise ValueError("Kein lesbares Hauptbild. Bitte ein Bild manuell laden.")
    return {"id": ident, "images": images, "source": "https://" + HOST + parsed.path}


class Editor(BaseHTTPRequestHandler):
    def send_data(self, code, body, mime):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path == "/catalog":
            return self.send_data(200, json.dumps(catalog()).encode(), "application/json")
        if path in ("/", "/editor"):
            self.send_response(302)
            self.send_header("Location", "/editor/")
            self.end_headers()
            return
        if path == "/editor/":
            path = "/editor/index.html"
        file = STATIC.get(path)
        if not file or not file.is_file():
            return self.send_error(404)
        mime = "text/html; charset=utf-8" if file.suffix == ".html" else "text/javascript"
        self.send_data(200, file.read_bytes(), mime)

    def do_POST(self):
        if (not self.allowed() or self.path != "/import" or
                self.headers.get("Origin") != "http://" + self.headers["Host"] or
                self.headers.get_content_type() != "text/plain"):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 2048:
                raise ValueError("Ungültige Linklänge.")
            result = import_base(self.rfile.read(length).decode())
        except ValueError as exc:
            self.send_data(400, json.dumps({"error": str(exc)}).encode(), "application/json")
            return
        self.send_data(200, json.dumps(result).encode(), "application/json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Editor) as server:
        url = f"http://127.0.0.1:{server.server_port}/editor/"
        print("Layout-Editor", url, flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
