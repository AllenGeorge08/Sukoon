"""HTTP server with no-cache headers for Sukoon frontend."""
from http.server import HTTPServer, SimpleHTTPRequestHandler


class NoCacheHTTPRequestHandler(SimpleHTTPRequestHandler):
    """HTTP request handler that adds Cache-Control: no-cache to all responses."""

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()


if __name__ == "__main__":
    import sys

    port = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    server = HTTPServer(("0.0.0.0", port), NoCacheHTTPRequestHandler)
    print(f"Serving on http://0.0.0.0:{port}")
    server.serve_forever()
