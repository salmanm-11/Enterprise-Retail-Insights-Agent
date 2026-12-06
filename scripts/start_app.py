"""Launch both FastAPI backend and Streamlit frontend from a single terminal.

Usage:
    python -m scripts.start_app
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import httpx


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    python_exe = sys.executable

    api_cmd = [
        python_exe,
        "-m",
        "uvicorn",
        "src.api.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]
    ui_cmd = [
        python_exe,
        "-m",
        "streamlit",
        "run",
        "frontend/app.py",
        "--server.address",
        "127.0.0.1",
        "--server.port",
        "8501",
    ]

    print("Starting FastAPI backend on http://127.0.0.1:8000 ...")
    api_proc = subprocess.Popen(api_cmd, cwd=root)

    # Wait briefly for backend readiness
    for _ in range(30):
        if api_proc.poll() is not None:
            print("Backend exited unexpectedly.")
            sys.exit(api_proc.returncode or 1)
        try:
            resp = httpx.get("http://127.0.0.1:8000/health", timeout=1.5)
            if resp.status_code == 200:
                print("Backend is healthy!")
                break
        except httpx.HTTPError:
            time.sleep(0.5)

    print("Starting Streamlit UI on http://127.0.0.1:8501 ...")
    ui_proc = subprocess.Popen(ui_cmd, cwd=root)

    try:
        while True:
            if api_proc.poll() is not None or ui_proc.poll() is not None:
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nShutting down backend and frontend...")
    finally:
        for proc in (ui_proc, api_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    main()
