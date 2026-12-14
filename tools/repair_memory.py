"""Locate repair history and import legacy SQLite data into an active profile."""
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import tempfile


if __package__:
    from .profile_checkpoint import CheckpointError, profile_active
else:
    from profile_checkpoint import CheckpointError, profile_active


HISTORY = "repair_history.sqlite"


def repair_history(root=Path(".")):
    """Select the same root as the native reader, without importing lessons."""
    return root / (".pi-profile" if profile_active(root) else "out") / HISTORY


def _history_binding(path):
    """Independent studies belong to their own path, live files to their profile and session."""
    path = Path(path).absolute()
    if path.is_symlink() or (path.exists() and path.stat().st_nlink != 1):
        raise CheckpointError("Repair history cannot be a symbolic link or hard link.")
    # Check the requested location and the target of any linked directory.
    resolved = path.resolve()
    token = None
    for candidate in {path, resolved}:
        parent = candidate.parent
        parts = tuple(map(os.path.normcase, candidate.parts))
        if ".pi-checkpoints" in parts or ".pi-profile" in parts[:-2]:
            raise CheckpointError("Cannot use a checkpoint as live repair history.")
        if ".pi-profile" in parts or parts[-2:] == ("out", HISTORY):
            if parent.is_symlink() or candidate != repair_history(parent.parent):
                raise CheckpointError("Use the active repair history for this run.")
            token = os.environ.get("PI_SESSION_TOKEN") or None
    return resolved, token


def checked_history(path):
    return _history_binding(path)[0]


def bind_history(path):
    """Keep the chosen checkout and lease across calls into the observer."""
    requested = Path(path).absolute()
    selected = _history_binding(requested)

    def current():
        if _history_binding(requested) != selected:
            raise CheckpointError("Repair history or session changed during observation.")
        return selected[0]

    return current


def import_repair_history(standalone, profile):
    """Called under the launcher's lease, before the first generation."""
    legacy = standalone / HISTORY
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
