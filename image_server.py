"""
image_server.py
---------------
A multithreaded HTTP server that serves images with CORS headers,
allowing Label Studio (on port 8080) to load images from this server.

Key improvement over SimpleHTTPServer:
  - ThreadingHTTPServer handles each request in its own thread,
    so multiple Label Studio users don't block each other.

Usage:
    python image_server.py --directory "C:\\Users\\user\\Desktop\\data\\organized"
"""
import argparse
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class CORSRequestHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, format, *args):
        pass  # suppress per-request logs


def main():
    parser = argparse.ArgumentParser(description="CORS-enabled image server for Label Studio")
    parser.add_argument("--directory", required=True,
                        help="Directory to serve (your organized/ folder)")
    parser.add_argument("--port", type=int, default=8082,
                        help="Port to serve on (default: 8082)")
    args = parser.parse_args()

    directory = os.path.abspath(args.directory)
    os.chdir(directory)

    # ThreadingHTTPServer spawns a new thread per request — no more queueing
    with ThreadingHTTPServer(("0.0.0.0", args.port), CORSRequestHandler) as server:
        print(f"Serving '{directory}' at http://localhost:{args.port}")
        print("Multithreaded — concurrent requests handled in parallel.")
        print("Press Ctrl+C to stop.\n")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    main()