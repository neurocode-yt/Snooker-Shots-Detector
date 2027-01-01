"""Run in a dedicated Edge app window, independent of the match server."""

import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import Response
    from apps.studio.server import create_studio
    from snooker_ai.config import default_config

    edge = next(
        Path(os.environ[key]) / "Microsoft/Edge/Application/msedge.exe"
        for key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")
        if key in os.environ
        and (Path(os.environ[key]) / "Microsoft/Edge/Application/msedge.exe").is_file()
    )
    with (
        tempfile.TemporaryDirectory(prefix="snooker-studio-", ignore_cleanup_errors=True) as tmp,
        socket.socket() as listener,
    ):
        listener.bind(("127.0.0.1", 0))
        host = "127.0.0.1:" + str(listener.getsockname()[1])
        prefix = "/" + secrets.token_urlsafe(24)
        root = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
        studio = create_studio(
            default_config(), Path(tmp), Path.home() / "Videos" / "Snooker Shorts"
        )
        root.mount(prefix, studio)
        closing = None

        @root.middleware("http")
        async def local(request: Request, call_next):
            nonlocal closing
            if (
                request.headers.get("host") != host
                or request.headers.get("origin", "http://" + host) != "http://" + host
            ):
                return Response(status_code=403)
            if request.url.path == prefix + "/close" and request.method == "POST":
                closing = time.monotonic()
                return Response(status_code=204)
            if request.url.path == prefix + "/":
                closing = None
            response = await call_next(request)
            response.headers["Referrer-Policy"] = "no-referrer"
            response.headers["X-Frame-Options"] = "DENY"
            return response

        server = uvicorn.Server(uvicorn.Config(root, log_config=None, access_log=False))

        def monitor():
            while not server.started:
                time.sleep(0.1)
            url = "http://" + host + prefix + "/"
            if sys.argv[1:] == ["--latest"]:
                url += "?latest=1"
            if len(sys.argv) == 3 and sys.argv[1] == "--project":
                from urllib.parse import urlencode

                url += "?" + urlencode({"project": sys.argv[2]})
            subprocess.Popen([str(edge), "--app=" + url, "--window-size=1440,940"])
            # Background windows can have their timers suspended for minutes.
            # Only shut down after an explicit page close, never for inactivity.
            while (
                closing is None
                or time.monotonic() - closing < 10
                or any(b["status"] == "rendering" for b in studio.state.exports.values())
            ):
                time.sleep(5)
            server.should_exit = True

        threading.Thread(target=monitor, daemon=True).start()
        server.run(sockets=[listener])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import ctypes

        ctypes.windll.user32.MessageBoxW(0, str(exc), "Snooker Shorts could not start", 16)
        raise
