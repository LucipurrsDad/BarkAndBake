# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Best-effort desktop notices owned by the frontend session."""

from html import escape
import logging
import os
from pathlib import Path
import shutil
import subprocess


def notify_generation(asset: str, elapsed: float, *, saved: Path | None = None, error: str | None = None):
    if os.environ.get("HUNYUAN_NOTIFY", "1") == "0":
        return
    notify = shutil.which("notify-send")
    if not notify:
        return
    minutes, seconds = divmod(round(elapsed), 60)
    lines = [escape(asset), f"Elapsed: {minutes}m {seconds}s"]
    if saved is not None:
        lines.append(escape(str(saved.parent)))
    if error:
        lines.append(escape(error[:1000]))
    title = "Generation failed" if error else "Generation complete"
    desktop_entry = os.environ.get("BARK_DESKTOP_ENTRY", "bark-and-bake")
    try:
        subprocess.run(
            [notify, "--app-name=Bark & Bake", f"--hint=string:desktop-entry:{desktop_entry}",
             "--hint=boolean:transient:false", "--icon=applications-graphics",
             "--urgency=normal", "--expire-time=15000", "--", title, "\n".join(lines)],
            check=True, capture_output=True, text=True, timeout=3,
        )
    except (OSError, subprocess.SubprocessError) as failure:
        logging.getLogger(__name__).warning("Desktop notification could not be delivered: %s", failure)
