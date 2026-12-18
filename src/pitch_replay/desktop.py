"""Native Desktop Application launcher for OpenPitch (Windows Edge WebView2 / macOS WebKit / GTK).

Runs the OpenPitch Studio backend on an ephemeral localhost port and opens a standalone,
chromeless-URL native OS desktop window via `pywebview`, exposing native file dialogs
and OS folder reveal helpers.
"""

from __future__ import annotations

from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import subprocess
import sys
import threading

from .studio import StudioState, _make_handler


class DesktopBridge:
    """JavaScript `window.pywebview.api` bridge for native OS dialogs and actions."""

    def __init__(self, state: StudioState, base_url: str):
        self._state = state
        self._base_url = base_url
        self._window = None

    def attach_window(self, window) -> None:
        self._window = window

    def pick_video_file(self) -> str | None:
        import webview

        if self._window is None:
            return None
        file_types = ("Video Files (*.mp4;*.mkv;*.mov;*.webm;*.avi)", "All files (*.*)")
        result = self._window.create_file_dialog(
            webview.OPEN_DIALOG, allow_multiple=False, file_types=file_types
        )
        if result and len(result) > 0:
            return str(result[0])
        return None

    def reveal_in_explorer(self, target_path: str | None = None) -> bool:
        path = Path(target_path) if target_path else self._state.build_dir
        if not path.exists():
            path = self._state.build_dir
        try:
            if sys.platform == "win32":
                if path.is_file():
                    subprocess.Popen(["explorer.exe", f"/select,{path.resolve()}"])
                else:
                    os.startfile(str(path.resolve()))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", "-R" if path.is_file() else "", str(path.resolve())])
            else:
                subprocess.Popen(["xdg-open", str((path.parent if path.is_file() else path).resolve())])
            return True
        except Exception:
            return False


def run_desktop_app(
    build_dir: Path = Path("build"),
    host: str = "127.0.0.1",
    port: int = 0,
    title: str = "OpenPitch Desktop — SofaScore Match Center, Veo Analysebrett & AI Head Coach",
) -> int:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    state = StudioState(build_dir)
    server = ThreadingHTTPServer((host, port), _make_handler(state))
    actual_port = server.server_port
    url = f"http://{host}:{actual_port}/?desktop=1"
    (state.build_dir / ".desktop_runtime.json").write_text(
        f'{{"url": "{url}", "port": {actual_port}, "pid": {os.getpid()}}}\n',
        encoding="utf-8",
    )

    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        import webview

        bridge = DesktopBridge(state, url)
        window = webview.create_window(
            title=title,
            url=url,
            js_api=bridge,
            width=1500,
            height=940,
            min_size=(1060, 700),
            background_color="#000000",
            text_select=True,
        )
        bridge.attach_window(window)
        webview.start(debug=False)
        return 0
    except ImportError:
        # Graceful fallback if pywebview is not installed: launch Edge/Chrome --app mode
        print(f"pywebview not installed; opening standalone app window at {url}")
        if sys.platform == "win32":
            for browser_cmd in ("msedge", "chrome"):
                try:
                    subprocess.Popen([browser_cmd, f"--app={url}", "--window-size=1500,940"])
                    srv_thread.join()
                    return 0
                except FileNotFoundError:
                    continue
        import webbrowser

        webbrowser.open(url)
        srv_thread.join()
        return 0
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    bdir = root / "build" if (root / "pyproject.toml").is_file() else Path("build")
    raise SystemExit(run_desktop_app(build_dir=bdir))
