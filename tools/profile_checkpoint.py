"""Quiescent, recoverable profile transactions for the native Pi launcher.

The Python layer only copies bytes and coordinates processes. Native Pi owns
the serialized cognition and learning state. RESTORE is a redo journal: no
managed reader starts until an interrupted restore has been completed.
"""
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import uuid


class CheckpointError(RuntimeError):
    pass


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise CheckpointError("Pi has an active session or writer; try after it finishes.") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def sync_dir(path):
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".next-" + uuid.uuid4().hex)
    try:
        with temporary.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
        sync_dir(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def valid_path(name):
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and not any(x in (".", "..") for x in path.parts) and "\\" not in name and ":" not in name


def process_alive(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE, read-only
        if not handle:
            return ctypes.get_last_error() != 87  # an inaccessible process is conservatively live
        try:
            return kernel.WaitForSingleObject(handle, 0) != 0
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path("/proc") / str(pid) / "stat"
    try:
        # A zombie cannot write, even when a container's init has not reaped it.
        return stat.read_text().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except (OSError, IndexError):
        return True


class ProfileStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.profile = self.root / ".pi-profile"
        self.control = self.root / ".pi-checkpoints"
        self.control.mkdir(exist_ok=True)
        (self.control / "generations").mkdir(exist_ok=True)
        (self.control / "writers").mkdir(exist_ok=True)
        self._digests = {}
        self._cached_bytes = 0

    def _file_digest(self, name, data):
        # A launcher sees the same images in HEAD and the working profile on
        # every turn. Reuse SHA-256 only after comparing all bytes, never by
        # timestamp or inode. Limit the extra resident file data to 16 MiB.
        cached = self._digests.get(name)
        if cached and cached[0] == data:
            return cached[1]
        result = digest(data)
        if cached:
            self._cached_bytes -= len(cached[0])
            del self._digests[name]
        if self._cached_bytes + len(data) <= 16 * 1024 * 1024:
            self._digests[name] = data, result
            self._cached_bytes += len(data)
        return result

    def read(self, name):
        path = self.control / name
        return json.loads(path.read_bytes()) if path.exists() else None

    def write(self, name, value):
        atomic(self.control / name, encoded(value))

    def idle(self):
        for path in (self.control / "writers").glob("*.lock"):
            with locked(path):
                claim = path.with_suffix(".json")
                if claim.exists():
                    record = json.loads(claim.read_bytes())
                    if record.get("pid") is None:
                        raise CheckpointError("A worker stopped during launch; verify its processes before recovering the profile.")
                    if process_alive(record["pid"]):
                        raise CheckpointError("Pi still has a running worker, even though its supervisor stopped.")
                    claim.unlink()

    def authorized(self):
        session = self.read("SESSION")
        if not session or os.environ.get("PI_SESSION_TOKEN") != session["token"]:
            raise CheckpointError("Start Pi through ./pi to use coordinated checkpoints.")

    def inventory(self):
        if self.profile.is_symlink():
            raise CheckpointError("The profile must be a real directory.")
        files, dirs = {}, []
        for path in sorted(self.profile.rglob("*")):
            name = path.relative_to(self.profile).as_posix()
            if not valid_path(name):
                raise CheckpointError("Profile path cannot be checkpointed portably: " + name)
            if path.is_symlink():
                raise CheckpointError("Profile symlinks cannot be checkpointed: " + name)
            if path.is_dir():
                dirs.append(name)
            elif path.is_file():
                files[name] = path
            else:
                raise CheckpointError("Unsupported profile entry: " + name)
        return files, dirs

    def commit(self, anchor=False):
        with locked(self.control / "gate.lock"):
            self.idle()
            if self.read("RESTORE"):
                raise CheckpointError("An interrupted restore must finish before saving.")
            files, dirs = self.inventory()
            previous = self.read("HEAD")
            previous_path, previous_meta = self.verify(previous) if previous else (None, None)
            generation = "g-" + uuid.uuid4().hex
            target = self.control / "generations" / generation
            meta = {"version": 1, "parent": previous, "files": {}, "dirs": dirs}
            unchanged = []
            try:
                for name, source in files.items():
                    before = source.stat()
                    data = source.read_bytes()
                    after = source.stat()
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise CheckpointError("Profile changed during checkpoint: " + name)
                    signature = [self._file_digest(name, data), len(data)]
                    if previous_meta and previous_meta["files"].get(name) == signature:
                        unchanged.append(name)
                    else:
                        atomic(target / "files" / name, data)
                    meta["files"][name] = signature
                if (files, dirs) != self.inventory():
                    raise CheckpointError("Profile changed during checkpoint.")
                if previous_meta and meta["files"] == previous_meta["files"] and dirs == previous_meta["dirs"]:
                    if anchor:
                        self.write("ANCHOR", previous)
                    return previous
                # Only materialize links after finding a real change. A no-op
                # commit still validates both copies, but writes no generation.
                for name in unchanged:
                    source = previous_path / "files" / name
                    destination = target / "files" / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(source, destination)
                    except OSError:
                        atomic(destination, source.read_bytes())
                raw = encoded(meta)
                for directory in sorted((p for p in target.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
                    sync_dir(directory)
                atomic(target / "manifest.json", raw)
                sync_dir(target.parent)
                pointer = {"generation": generation, "digest": digest(raw)}
                self.write("HEAD", pointer)
                if anchor or not self.read("ANCHOR"):
                    self.write("ANCHOR", pointer)
                return pointer
            except BaseException:
                if (self.read("HEAD") or {}).get("generation") != generation:
                    shutil.rmtree(target, ignore_errors=True)
                raise

    def verify(self, pointer):
        if not isinstance(pointer, dict):
            raise CheckpointError("No checkpoint is available.")
        name = pointer.get("generation", "")
        if len(name) != 34 or not name.startswith("g-") or any(c not in "0123456789abcdef" for c in name[2:]):
            raise CheckpointError("Invalid checkpoint generation.")
        target = self.control / "generations" / name
        raw = (target / "manifest.json").read_bytes()
        if digest(raw) != pointer.get("digest"):
            raise CheckpointError("Checkpoint manifest failed its integrity check.")
        meta = json.loads(raw)
        if meta.get("version") != 1:
            raise CheckpointError("Unsupported checkpoint version.")
        for path in [*meta["files"], *meta["dirs"]]:
            if not valid_path(path):
                raise CheckpointError("Invalid checkpoint path.")
        for path, (expected, size) in meta["files"].items():
            source = target / "files" / path
            if source.is_symlink():
                raise CheckpointError("Invalid checkpoint file.")
            data = source.read_bytes()
            if len(data) != size or self._file_digest(path, data) != expected:
                raise CheckpointError("Checkpoint file failed its integrity check: " + path)
        return target, meta

    def _restore(self, pointer):
        target, meta = self.verify(pointer)  # validate everything before changing anything
        current, dirs = self.inventory()
        for name in current:
            if name not in meta["files"]:
                (self.profile / name).unlink()
        for name in sorted(dirs, key=lambda x: len(PurePosixPath(x).parts), reverse=True):
            if name not in meta["dirs"]:
                (self.profile / name).rmdir()
        for name in meta["dirs"]:
            (self.profile / name).mkdir(parents=True, exist_ok=True)
        for name in meta["files"]:
            atomic(self.profile / name, (target / "files" / name).read_bytes())
        # Also flush retained directories whose only change was a deletion.
        for name in sorted(meta["dirs"], key=lambda x: len(PurePosixPath(x).parts), reverse=True):
            sync_dir(self.profile / name)
        sync_dir(self.profile)
        self.write("HEAD", pointer)
        (self.control / "RESTORE").unlink(missing_ok=True)
        sync_dir(self.control)

    def restore(self, pointer):
        with locked(self.control / "gate.lock"):
            self.idle()
            self.verify(pointer)
            self.inventory()
            self.write("RESTORE", pointer)
            self._restore(pointer)

    @contextmanager
    def session(self, initialize=None):
        with locked(self.control / "session.lock"):
            with locked(self.control / "gate.lock"):
                self.idle()
                pending = self.read("RESTORE")
                previous = self.read("SESSION")
                if previous and previous.get("child_state") == "starting":
                    # The child may have started reading SESSION before Popen
                    # returned. A separate receipt binds its PID to this launch.
                    child = self.read("CHAT_CHILD")
                    if not child or not previous.get("launch") or child.get("launch") != previous["launch"]:
                        raise CheckpointError("Pi stopped during process launch; verify its processes before recovery.")
                    previous.update(child_state="running", child_pid=child["pid"])
                if previous and previous.get("child_state") == "running" and process_alive(previous["child_pid"]):
                    raise CheckpointError("The previous native Pi process is still running.")
                if previous:
                    # A delayed supervisor from the stopped chat must not
                    # acquire its first lease after we check for active writers.
                    self.write("SESSION", {"token": uuid.uuid4().hex, "pid": os.getpid(), "child_state": "none"})
                (self.control / "CHAT_CHILD").unlink(missing_ok=True)
            if initialize is not None:
                initialize()
            if pending:
                self.restore(pending)
            elif previous and self.read("HEAD"):
                self.restore(self.read("HEAD"))
            if not self.read("HEAD"):
                self.commit(anchor=True)
            token = uuid.uuid4().hex
            self.write("SESSION", {"token": token, "pid": os.getpid(), "child_state": "none"})
            old = os.environ.get("PI_SESSION_TOKEN")
            os.environ["PI_SESSION_TOKEN"] = token
            try:
                yield
                self.commit()
                (self.control / "SESSION").unlink()
                sync_dir(self.control)
            finally:
                if old is None:
                    os.environ.pop("PI_SESSION_TOKEN", None)
                else:
                    os.environ["PI_SESSION_TOKEN"] = old

    def run_chat(self, args):
        self.authorized()
        record = self.read("SESSION")
        # Commit each quiescent turn before chat prints its reply. Only the
        # native child inherits the request writer and acknowledgement reader.
        with ExitStack() as parent:
            with ExitStack() as inherited:
                requests, send = os.pipe()
                parent.callback(os.close, requests)
                inherited.callback(os.close, send)
                receive, replies = os.pipe()
                parent.callback(os.close, replies)
                inherited.callback(os.close, receive)
                handles = [send, receive]
                options = {"pass_fds": handles}
                if os.name == "nt":
                    import msvcrt
                    handles = [msvcrt.get_osfhandle(fd) for fd in handles]
                    for handle in handles:
                        os.set_handle_inheritable(handle, True)
                    info = subprocess.STARTUPINFO(lpAttributeList={"handle_list": handles})
                    options = dict(startupinfo=info, stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr)
                # Keep SESSION immutable for the entire native process. On
                # Windows a reader can block os.replace, and a simultaneous
                # open can mistake a replacement for a missing session.
                record.update(child_state="starting", launch=uuid.uuid4().hex, commit_pipes=handles)
                self.write("SESSION", record)
                try:
                    child = subprocess.Popen(args, **options)
                except OSError:
                    del record["commit_pipes"], record["launch"]
                    record["child_state"] = "none"
                    self.write("SESSION", record)
                    raise
            self.write("CHAT_CHILD", {"launch": record["launch"], "pid": child.pid})
            while True:
                request = os.read(requests, 1)
                if not request:
                    break
                if request != b"C":
                    raise CheckpointError("Invalid checkpoint request.")
                error = b""
                try:
                    self.authorized()
                    self.commit()
                except (CheckpointError, OSError, ValueError, KeyError) as exc:
                    message = ("Checkpoint unavailable: " + str(exc)).encode("utf-8", "replace")
                    error = message[:255].decode("utf-8", "ignore").encode("utf-8")
                if os.write(replies, bytes([len(error)]) + error) != len(error) + 1:
                    raise CheckpointError("Incomplete checkpoint acknowledgement.")
            result = child.wait()
        del record["commit_pipes"], record["launch"]
        record["child_state"] = "done"
        self.write("SESSION", record)
        (self.control / "CHAT_CHILD").unlink(missing_ok=True)
        return result

    def worker(self, args):
        path = self.control / "writers" / (uuid.uuid4().hex + ".lock")
        claim = path.with_suffix(".json")
        with locked(path):
            with locked(self.control / "gate.lock"):
                self.authorized()
                atomic(claim, encoded({"pid": None}))
            try:
                child = subprocess.Popen(args)
            except OSError:
                claim.unlink()
                raise
            try:
                atomic(claim, encoded({"pid": child.pid}))
                return child.wait()
            finally:
                if child.poll() is not None:
                    claim.unlink(missing_ok=True)


def main():
    store = ProfileStore(Path.cwd())
    command = sys.argv[1] if len(sys.argv) > 1 else "status"
    if command == "worker":
        return store.worker(sys.argv[2:])
    store.authorized()
    if command == "commit":
        store.commit()
    elif command == "checkpoint":
        store.commit(anchor=True)
        print("Pi checkpoint saved.")
    elif command == "rollback":
        store.restore(store.read("ANCHOR"))
        print("Pi restored its checkpoint, including observations and learned state.")
    elif command == "status":
        pointer = store.read("HEAD")
        _, meta = store.verify(pointer)
        print("Pi checkpoint: " + str(len(meta["files"])) + " profile files. Rollback checkpoint: " + str(store.read("ANCHOR") is not None) + ".")
    else:
        raise CheckpointError("Unknown checkpoint operation.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (CheckpointError, OSError, ValueError, KeyError) as exc:
        print("Checkpoint unavailable: " + str(exc), file=sys.stderr)
        sys.exit(1)
