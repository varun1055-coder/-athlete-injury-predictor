#!/usr/bin/env python3
"""
Simple HTTP server to test the UI
"""
import http.server
import socketserver
import os
import json
from pathlib import Path

# Use current working directory approach
BASE_DIR = Path.cwd()
SRC_DIR = BASE_DIR / "src"
LOG_FILE = BASE_DIR / "results" / "predictions_log.csv"

class MyHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        try:
            if self.path.startswith("/api/log"):
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                
                # Try to read actual data
                try:
                    import pandas as pd
                    if LOG_FILE.exists():
                        df = pd.read_csv(LOG_FILE)
                        # Clean the data
                        df = df.where(pd.notnull(df), None)
                        rows = df.to_dict(orient="records")
                        response = {
                            "rows": rows,
                            "athletes": sorted(df["athlete_id"].dropna().unique().tolist()) if "athlete_id" in df.columns else [],
                            "movements": sorted(df["movement"].dropna().unique().tolist()) if "movement" in df.columns else [],
                            "total": len(rows)
                        }
                    else:
                        response = {"rows": [], "athletes": [], "movements": [], "total": 0}
                except Exception as e:
                    print(f"Error reading CSV: {e}")
                    response = {"error": str(e), "rows": [], "athletes": [], "movements": [], "total": 0}
                
                self.wfile.write(json.dumps(response).encode())
                return
            elif self.path.startswith("/health"):
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"ok": True, "status": "running"}).encode())
                return
            elif self.path == "/" or self.path == "/index.html":
                self.path = "/templates/index.html"
            elif self.path.startswith("/static/"):
                # Serve static files from the static directory
                pass
            
            super().do_GET()
        except Exception as e:
            print(f"Server error: {e}")
            self.send_response(500)
            self.end_headers()
            self.wfile.write(f"Server Error: {e}".encode())

if __name__ == "__main__":
    os.chdir(str(SRC_DIR))
    PORT = 8080
    
    with socketserver.TCPServer(("", PORT), MyHTTPRequestHandler) as httpd:
        print(f"Server running at http://localhost:{PORT}")
        httpd.serve_forever()