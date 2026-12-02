"""Regenerate docs/demo.html (an animated replay of the demo session) from real CLI output.

python demo/make_replay.py
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import tempfile
from pathlib import Path

from demo import SESSION, run

ROOT = Path(__file__).resolve().parent.parent


def capture_session() -> list[dict[str, str]]:
    data_dir = Path(tempfile.mkdtemp(prefix="ragsys-replay-"))
    try:
        steps = []
        for shown, argv, caption in SESSION:
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                run(argv, data_dir)
            steps.append({"cmd": f"rag {shown}", "out": buffer.getvalue().rstrip(), "cap": caption})
        return steps
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)


def main() -> None:
    template = (ROOT / "demo" / "replay_template.html").read_text("utf-8")
    html = template.replace("__STEPS__", json.dumps(capture_session()))
    (ROOT / "docs" / "demo.html").write_text(html, "utf-8")
    print("wrote docs/demo.html")


if __name__ == "__main__":
    main()
