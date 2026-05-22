#!/usr/bin/env python3
"""Tiny static dev server for Burpee Coach.

Serves this folder at http://localhost:8000 with no-cache headers, so a plain
browser refresh always loads the latest HTML/JS/CSS — no server restart needed
after edits. Run:  python serve.py
"""
import http.server
import os
import socketserver

PORT = 8000
os.chdir(os.path.dirname(os.path.abspath(__file__)))


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def log_message(self, fmt, *args):  # keep the console quiet
        pass


# Threaded so streaming a video doesn't block other requests (JS/CSS/second clip).
http.server.ThreadingHTTPServer.allow_reuse_address = True
with http.server.ThreadingHTTPServer(("127.0.0.1", PORT), NoCacheHandler) as httpd:
    httpd.daemon_threads = True
    print(f"Burpee Coach dev server: http://localhost:{PORT}  (no-cache, threaded, serving {os.getcwd()})")
    httpd.serve_forever()
