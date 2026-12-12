"""3D talking avatar (met4citizen/TalkingHead, MIT) inside JARVIS.

Opens a separate avatar window with a full-body 3D avatar (Ready Player Me
GLB, ARKit + Oculus visemes) that lip-syncs speech, shows expressions and
gestures, and follows the mouse with its eyes. No limit on avatar choice:
pass any compatible GLB URL to load a different avatar.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_proc: subprocess.Popen | None = None


def _send(msg: dict) -> None:
    if _proc and _proc.stdin and _proc.poll() is None:
        _proc.stdin.write(json.dumps(msg) + "\n")
        _proc.stdin.flush()


def avatar3d(parameters: dict, player=None, **_) -> str:
    global _proc
    action = str(parameters.get("action") or "open").lower()
    if action == "open":
        if _proc and _proc.poll() is None:
            return "3D avatar window is already open."
        script = Path(__file__).resolve().parents[1] / "gui" / "avatar3d_window.py"
        _proc = subprocess.Popen(
            [sys.executable, str(script)],
            stdin=subprocess.PIPE, text=True,
        )
        return "3D avatar window opened."
    if action == "close":
        if _proc and _proc.poll() is None:
            _proc.terminate()
        _proc = None
        return "3D avatar window closed."
    if not _proc or _proc.poll() is not None:
        avatar3d({"action": "open"})
    if action == "speak":
        _send({"speak": str(parameters.get("text") or "")})
        return "Avatar is speaking."
    if action == "gesture":
        _send({"gesture": str(parameters.get("gesture") or "wave")})
        return "Avatar gesture played."
    if action == "mood":
        _send({"mood": str(parameters.get("mood") or "happy")})
        return "Avatar mood set."
    if action == "load":
        _send({"load": str(parameters.get("url") or "")})
        return "Loading avatar model."
    return f"Unknown avatar3d action: {action}"


TOOL = {
    "name": "avatar3d",
    "description": (
        "3D talking avatar window. action='open' shows the avatar, "
        "'speak' (text) lip-syncs speech, 'gesture' (wave/thumbsup/etc), "
        "'mood' (happy/sad/angry/neutral), 'load' (url) swaps to any "
        "Ready Player Me / compatible GLB avatar, 'close' hides it."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {"type": "STRING"},
            "text": {"type": "STRING"},
            "gesture": {"type": "STRING"},
            "mood": {"type": "STRING"},
            "url": {"type": "STRING"},
        },
        "required": ["action"],
    },
    "handler": avatar3d,
}
