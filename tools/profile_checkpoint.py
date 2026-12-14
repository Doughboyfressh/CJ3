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
import struct
import subprocess
import sys
import uuid


class CheckpointError(RuntimeError):
    pass


# Match profile_mode in src/pi/chatprofile.pi, including Windows text
# mode. Only an absent marker outside a live session selects out/.
ACTIVE_MARKERS = (b"1", b"1\n", b"1\r\n")


def _profile_marker(root):
    profile = root / ".pi-profile"
    marker = profile / "active"
    if profile.is_symlink() or (profile.exists() and not profile.is_dir()) or marker.is_symlink():
        raise CheckpointError("The profile and its marker must be local files.")
    if marker.is_file():
        with marker.open("rb") as stream:
            if stream.read(4) in ACTIVE_MARKERS:
                return True
    elif not marker.exists() and not (root / ".pi-checkpoints/SESSION").exists():
        return False
    raise CheckpointError("Invalid or missing Pi profile marker.")


def require_session(session):
    token = session.get("token") if isinstance(session, dict) else None
    if not isinstance(token, str) or not 0 < len(token) <= 128 or os.environ.get("PI_SESSION_TOKEN") != token:
        raise CheckpointError("Start Pi through ./pi to use coordinated checkpoints.")


def _active_session(root):
    """Only a token-free process can become standalone when SESSION disappears."""
    control = root / ".pi-checkpoints"
    lease = control / "SESSION"
    pending = control / "RESTORE"
    if control.is_symlink() or (control.exists() and not control.is_dir()) or lease.is_symlink():
        raise CheckpointError("Invalid Pi checkpoint directory or session.")
    if pending.is_symlink() or pending.exists():
        raise CheckpointError("An interrupted restore must finish. Restart ./pi.")
    if not lease.exists():
        if os.environ.get("PI_SESSION_TOKEN"):
            raise CheckpointError("Expired Pi session. Restart ./pi.")
        return None
    if not lease.is_file():
        raise CheckpointError("Unreadable Pi session. Restart ./pi.")
    with lease.open("rb") as stream:
        raw = stream.read(1025)
    try:
        record = json.loads(raw)
    except ValueError as exc:
        raise CheckpointError("Unreadable Pi session. Restart ./pi.") from exc
    if len(raw) > 1024 or encoded(record) != raw:
        raise CheckpointError("Invalid Pi session. Restart ./pi.")
    require_session(record)
    return record


def profile_active(root=Path(".")):
    active = _profile_marker(root)
    _active_session(root)
    return active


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


IMAGE = "pi_softwell.swssd"
PAGE = 4096
MAX_PAGES = 4096
MAX_PACKS = 32


def generation_name(name):
    return (isinstance(name, str) and len(name) == 34 and name.startswith("g-")
            and all(c in "0123456789abcdef" for c in name[2:]))


def image_page_count(logical, count):
    if (type(logical) is not int or logical % PAGE or not 0 < logical <= 2**30
            or not 1 <= count <= min(MAX_PAGES, logical // PAGE)):
        raise CheckpointError("Invalid Softwell image dimensions.")
    return logical // PAGE


def archive_image(target, data, previous):
    """Persist only new pages in one immutable pack. References go straight
    to the owning generation, never through a chain of prior manifests."""
    if len(data) < 56 or not data.startswith(b"SWPG0001"):
        raise CheckpointError("Truncated or unsupported Softwell image.")
    logical, count = struct.unpack_from("<QQ", data, 8)
    limit = image_page_count(logical, count)
    view = memoryview(data)
    if len(data) != 56 + count * (8 + PAGE) or hashlib.sha256(view[:-32]).digest() != data[-32:]:
        raise CheckpointError("Softwell image failed its integrity check.")
    available = {key: (owner, slot) for _, key, owner, slot in previous}
    # Occasionally consolidate to bound the number of pack opens per restore.
    if len({owner for owner, _ in available.values()}) >= MAX_PACKS:
        available.clear()
    pages = []
    pack = bytearray()
    for i in range(count):
        start = 24 + i * (8 + PAGE)
        number, = struct.unpack_from("<Q", data, start)
        if number >= limit or (pages and number <= pages[-1][0]):
            raise CheckpointError("Invalid Softwell page index.")
        block = view[start + 8:start + 8 + PAGE]
        key = digest(block)
        if key not in available:
            available[key] = target.name, len(pack) // PAGE
            pack.extend(block)
        pages.append([number, key, *available[key]])
    if pack:
        atomic(target / "softwell.pages", pack)
    return {"logical": logical, "pages": pages}


def read_image(generations, image):
    """Rebuild the exact native stream, checking every referenced page.
    The ordinary file signature also covers ordering, header and trailer."""
    pages = image["pages"]
    logical = image["logical"]
    limit = image_page_count(logical, len(pages))
    data = bytearray(24 + len(pages) * (8 + PAGE))
    struct.pack_into("<8sQQ", data, 0, b"SWPG0001", logical, len(pages))
    packs = {}
    for i, (number, key, owner, slot) in enumerate(pages):
        if (not generation_name(owner) or type(slot) is not int or not 0 <= slot < MAX_PAGES
                or type(number) is not int or not 0 <= number < limit
                or (i and number <= pages[i - 1][0])):
            raise CheckpointError("Invalid Softwell page reference.")
        start = 24 + i * (8 + PAGE)
        struct.pack_into("<Q", data, start, number)
        packs.setdefault(owner, []).append((slot, key, start + 8))
    if len(packs) > MAX_PACKS:
        raise CheckpointError("Too many Softwell page packs.")
    for owner, records in packs.items():
        path = generations / owner / "softwell.pages"
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            raise CheckpointError("Invalid Softwell page pack.")
        with path.open("rb") as pack:
            for slot, key, start in records:
                pack.seek(slot * PAGE)
                block = pack.read(PAGE)
                if len(block) != PAGE or digest(block) != key:
                    raise CheckpointError("Softwell page failed its integrity check.")
                data[start:start + PAGE] = block
    data.extend(hashlib.sha256(data).digest())
    return data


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
        for path in (self.control, self.control / "generations", self.control / "writers"):
            if path.is_symlink():
                raise CheckpointError("Checkpoint directories must belong to this checkout.")
            path.mkdir(exist_ok=True)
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
        if path.is_symlink():
            raise CheckpointError("Checkpoint records cannot be links.")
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
        record = _active_session(self.root)
        if record is None:
            raise CheckpointError("Start Pi through ./pi to use coordinated checkpoints.")
        self.require_profile()
        return record

    def require_profile(self):
        if not _profile_marker(self.root):
            raise CheckpointError("Invalid or missing Pi profile marker.")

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
            if _active_session(self.root) is not None:
                self.require_profile()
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
                        if name == IMAGE and "softwell" in previous_meta:
                            meta["softwell"] = previous_meta["softwell"]
                        else:
                            unchanged.append(name)
                    elif name == IMAGE and data.startswith(b"SWPG"):
                        prior = (previous_meta or {}).get("softwell", {}).get("pages", [])
                        meta["softwell"] = archive_image(target, data, prior)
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
                if "softwell" in meta:
                    meta["version"] = 2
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
        target, meta, _ = self._verify(pointer)
        return target, meta

    def _verify(self, pointer):
        if not isinstance(pointer, dict):
            raise CheckpointError("No checkpoint is available.")
        name = pointer.get("generation", "")
        if not generation_name(name):
            raise CheckpointError("Invalid checkpoint generation.")
        target = self.control / "generations" / name
        raw = (target / "manifest.json").read_bytes()
        if digest(raw) != pointer.get("digest"):
            raise CheckpointError("Checkpoint manifest failed its integrity check.")
        meta = json.loads(raw)
        if meta.get("version") != (2 if "softwell" in meta else 1):
            raise CheckpointError("Unsupported checkpoint version.")
        image = None
        if "softwell" in meta:
            if IMAGE not in meta["files"]:
                raise CheckpointError("Missing Softwell image signature.")
            image = read_image(target.parent, meta["softwell"])
        for path in [*meta["files"], *meta["dirs"]]:
            if not valid_path(path):
                raise CheckpointError("Invalid checkpoint path.")
        for path, (expected, size) in meta["files"].items():
            source = target / "files" / path
            if source.is_symlink():
                raise CheckpointError("Invalid checkpoint file.")
            data = image if path == IMAGE and image is not None else source.read_bytes()
            if len(data) != size or self._file_digest(path, data) != expected:
                raise CheckpointError("Checkpoint file failed its integrity check: " + path)
        return target, meta, image

    def _restore(self, pointer):
        target, meta, image = self._verify(pointer)  # validate everything before changing anything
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
            data = image if name == IMAGE and image is not None else (target / "files" / name).read_bytes()
            atomic(self.profile / name, data)
        # Also flush retained directories whose only change was a deletion.
        for name in sorted(meta["dirs"], key=lambda x: len(PurePosixPath(x).parts), reverse=True):
            sync_dir(self.profile / name)
        sync_dir(self.profile)
        self.write("HEAD", pointer)
        (self.control / "RESTORE").unlink(missing_ok=True)
        sync_dir(self.control)

    def restore(self, pointer):
        self._begin_restore(pointer, recovering=False)

    def _begin_restore(self, pointer, recovering):
        with locked(self.control / "gate.lock"):
            if not recovering and _active_session(self.root) is not None:
                self.require_profile()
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
            # Recovery owns the profile before any legacy importer. Losing
            # the working directory must not turn a restart into a first run.
            head = self.read("HEAD")
            if pending:
                self._begin_restore(pending, recovering=True)
            elif head and (previous or not self.profile.exists()):
                self._begin_restore(head, recovering=True)
            if initialize is not None:
                initialize()
            self.require_profile()
            if not head and not pending:
                self.commit(anchor=True)
            elif not pending and not previous:
                # A chat or a directly supervised worker can inherit
                # standalone lessons since HEAD. A crash before the first
                # turn must recover those bytes too. Keep the bookmark.
                self.commit()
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
        record = self.authorized()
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
                    child = subprocess.Popen(args, cwd=self.root, **options)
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
                child = subprocess.Popen(args, cwd=self.root)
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
