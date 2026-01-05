#!/usr/bin/env python3

import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse
import cgi

from inference import recognize_from_filename, recognize_from_audio_file
from recommend import recommend


def json_response(data, status=200):
    body = json.dumps(data).encode("utf-8")
    return status, body


def read_json(handler):
    length = int(handler.headers.get("Content-Length", "0"))
    raw = handler.rfile.read(length) if length > 0 else b"{}"
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return {}


class Handler(BaseHTTPRequestHandler):

    def _send(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self._send(200, b"{}")

    def do_GET(self):
        path = urlparse(self.path).path

        if path in ("/", "/health"):
            status, body = json_response({
                "ok": True,
                "service": "ai-engine"
            })
            return self._send(status, body)

        if path == "/routes":
            status, body = json_response({
                "routes": [
                    "GET /health",
                    "POST /recognize",
                    "POST /recommend"
                ]
            })
            return self._send(status, body)

        status, body = json_response({
            "ok": False,
            "error": "Not Found",
            "path": path
        }, 404)
        return self._send(status, body)

    def do_POST(self):
        path = urlparse(self.path).path
        content_type = self.headers.get("Content-Type", "")

        # -------- RECOGNIZE --------
        if path == "/recognize":

            # JSON → filename
            if "application/json" in content_type:
                payload = read_json(self)
                filename = str(payload.get("filename", "unknown"))
                result = recognize_from_filename(filename)
                status, body = json_response(result)
                return self._send(status, body)

            # UPLOAD → multipart/form-data
            if "multipart/form-data" in content_type:
                try:
                    form = cgi.FieldStorage(
                        fp=self.rfile,
                        headers=self.headers,
                        environ={
                            "REQUEST_METHOD": "POST",
                            "CONTENT_TYPE": content_type,
                        },
                    )

                    if "file" not in form:
                        status, body = json_response(
                            {"predicted_subgenre": "unknown", "confidence": 0.0, "error": "missing file"},
                            400,
                        )
                        return self._send(status, body)

                    fileitem = form["file"]
                    if isinstance(fileitem, list):
                        fileitem = fileitem[0]

                    filename = fileitem.filename or "upload.mp3"

                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                        tmp.write(fileitem.file.read())
                        tmp_path = tmp.name

                    try:
                        result = recognize_from_audio_file(tmp_path, name_hint=filename)
                    finally:
                        os.remove(tmp_path)

                    status, body = json_response(result)
                    return self._send(status, body)

                except Exception as e:
                    status, body = json_response(
                        {"predicted_subgenre": "unknown", "confidence": 0.0, "error": str(e)},
                        500,
                    )
                    return self._send(status, body)

            status, body = json_response(
                {"predicted_subgenre": "unknown", "confidence": 0.0, "error": "unsupported content-type"},
                415,
            )
            return self._send(status, body)

        # -------- RECOMMEND --------
        if path == "/recommend":
            payload = read_json(self)
            predicted = str(payload.get("predicted_subgenre", "unknown"))
            embedding = payload.get("embedding")
            recos = recommend(predicted, embedding)
            status, body = json_response({"recommendations": recos})
            return self._send(status, body)

        status, body = json_response({"ok": False, "error": "Not Found"}, 404)
        return self._send(status, body)


def run():
    HOST = os.environ.get("HOST", "0.0.0.0")
    PORT = int(os.environ.get("PORT", "8000"))
    server = HTTPServer((HOST, PORT), Handler)
    print("✅ ai-engine running on http://127.0.0.1:8000")
    print("   GET  /health")
    print("   POST /recognize   (JSON filename OR upload multipart file)")
    print("   POST /recommend")
    server.serve_forever()


if __name__ == "__main__":
    run()