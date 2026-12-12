"""Standalone 3D avatar window (TalkingHead + Ready Player Me GLB).

Launched as a subprocess by actions/avatar3d.py. Reads JSON lines on stdin:
{"speak": "text"} / {"gesture": "wave"} / {"mood": "happy"} / {"load": "url"}
"""
import json
import sys
from pathlib import Path

from PyQt6.QtCore import QThread, QUrl, pyqtSignal
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import QApplication, QMainWindow


class _Stdin(QThread):
    line = pyqtSignal(str)

    def run(self):
        for raw in sys.stdin:
            if raw.strip():
                self.line.emit(raw.strip())


def main() -> int:
    app = QApplication(sys.argv)
    win = QMainWindow()
    win.setWindowTitle("4LE Avatar")
    win.resize(520, 720)
    view = QWebEngineView()
    html = Path(__file__).resolve().parents[1] / "assets" / "avatar3d" / "index.html"
    view.load(QUrl.fromLocalFile(str(html)))
    win.setCentralWidget(view)
    win.show()

    def handle(raw: str):
        try:
            msg = json.loads(raw)
        except Exception:
            return
        page = view.page()
        if msg.get("speak"):
            page.runJavaScript(f"window.avatarSpeak({json.dumps(msg['speak'])})")
        elif msg.get("gesture"):
            page.runJavaScript(f"window.avatarGesture({json.dumps(msg['gesture'])})")
        elif msg.get("mood"):
            page.runJavaScript(f"window.avatarMood({json.dumps(msg['mood'])})")
        elif msg.get("load"):
            page.runJavaScript(f"window.avatarLoad({json.dumps(msg['load'])})")

    reader = _Stdin()
    reader.line.connect(handle)
    reader.start()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
