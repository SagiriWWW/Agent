"""Launch the bundled local workbench or its offline demonstration."""

import argparse
import multiprocessing
import os
from pathlib import Path
import shutil
import socket
import sys
import webbrowser

import uvicorn


class BrowserServer(uvicorn.Server):
    def __init__(self, config, url, open_browser):
        super().__init__(config)
        self.url = url
        self.open_browser = open_browser

    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            print(f"Aircraft Agent: {self.url}", flush=True)
            if self.open_browser:
                webbrowser.open(self.url)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aircraft Agent for Windows")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()

    bundle = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
    data = Path(os.environ["LOCALAPPDATA"]) / "Aircraft Agent"
    data.mkdir(parents=True, exist_ok=True)
    os.chdir(data)
    env_file = data / ".env"
    try:
        with env_file.open("xb") as target, (bundle / ".env.example").open("rb") as source:
            shutil.copyfileobj(source, target)
    except FileExistsError:
        pass

    if args.demo:
        from aircraft_agent.interface.cli import main as cli_main
        sys.argv = [sys.argv[0], "--demo"]
        cli_main()
        return

    from aircraft_agent.interface.app import app

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            listener.bind(("127.0.0.1", 8000 if args.port is None else args.port))
        except OSError as exc:
            if args.port is not None or exc.winerror != 10048:
                raise
            listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        config = uvicorn.Config(
            app, host="127.0.0.1", port=port, loop="asyncio",
            http="h11", ws="none", proxy_headers=False,
        )
        BrowserServer(config, f"http://127.0.0.1:{port}/", not args.no_browser).run(sockets=[listener])


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
