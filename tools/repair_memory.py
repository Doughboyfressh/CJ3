"""Locate repair history and import legacy SQLite data into an active profile."""
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import tempfile


if __package__:
    from .profile_checkpoint import profile_active
else:
    from profile_checkpoint import profile_active


def repair_history():
    """Select the same root as the native reader, without importing lessons."""
    return Path(".pi-profile" if profile_active() else "out") / "repair_history.sqlite"


def import_repair_history(standalone, profile):
    """Called under the launcher's lease, before the first generation."""
    legacy = standalone / "repair_history.sqlite"
    target = profile / legacy.name
    if target.exists() or legacy.is_symlink() or not legacy.is_file():
        return

    # Snapshot committed data, including WAL pages. Publish only a complete
    # database and leave an already installed history intact on a racing launch.
    with tempfile.TemporaryDirectory(dir=profile) as directory:
        snapshot = Path(directory) / legacy.name
        with closing(sqlite3.connect(legacy.resolve().as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(snapshot)) as dest:
                source.backup(dest)
        try:
            os.link(snapshot, target)
        except FileExistsError:
            pass
