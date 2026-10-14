"""
Local server for the presentation.

Plain `python -m http.server` lets the browser cache CSS/JS aggressively, so an
edit can appear not to have landed until a hard refresh. That is a bad surprise
mid-presentation, so this sends no-store on everything.

It also swallows the connection-reset tracebacks the browser triggers whenever it
aborts a partial video request, which is normal behaviour but fills the console
with alarming-looking stack traces while you are standing in front of people.
"""
import sys
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
FAVICON = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    b'<rect width="32" height="32" rx="7" fill="#0f0f0f"/>'
    b'<circle cx="16" cy="16" r="5" fill="#0c76fe"/></svg>'
)


class PresentationHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(Path(__file__).resolve().parent), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def do_GET(self):
        if self.path.split("?")[0] == "/favicon.ico":
            self.send_response(200)
            self.send_header("Content-Type", "image/svg+xml")
            self.send_header("Content-Length", str(len(FAVICON)))
            self.end_headers()
            self.wfile.write(FAVICON)
            return
        super().do_GET()

    def handle(self):
        # the browser aborts range requests on every video seek/scroll-away
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):
            pass

    def log_message(self, fmt, *args):
        # only surface real problems
        if args and not str(args[1]).startswith(("2", "3")):
            super().log_message(fmt, *args)


if __name__ == "__main__":
    print(f"\n  Deepfake Detection V2 - serving at http://localhost:{PORT}")
    print("  Keep this window open. Ctrl+C to stop.\n")
    try:
        ThreadingHTTPServer(("", PORT), PresentationHandler).serve_forever()
    except KeyboardInterrupt:
        print("\n  Stopped.\n")
