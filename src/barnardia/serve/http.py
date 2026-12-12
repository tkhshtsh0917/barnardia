"""Local REST transport for the shared ranking service."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY = 4 * 1024 * 1024


def serve(service, host, port):
    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def reply(self, status, value):
            body = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/v1/rerank":
                return self.reply(404, {"error": "unknown path"})
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {"error": "expected application/json"})
            try:
                length = int(self.headers.get("Content-Length", "-1"))
                if not 0 <= length <= MAX_BODY:
                    return self.reply(413, {"error": "supply a body of up to 4 MiB"})
                data = json.loads(self.rfile.read(length))
                result = service(data)
            except ValueError as error:
                return self.reply(400, {"error": str(error)})
            except Exception:
                return self.reply(500, {"error": "ranking failed"})

            self.reply(200, result)

    with ThreadingHTTPServer((host, port), Handler) as server:
        server.serve_forever()
