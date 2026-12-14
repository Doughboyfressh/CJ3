"""Transaction failure, process exclusion, and native continuation checks."""
from pathlib import Path
import json
import os
import shutil
import sqlite3
import subprocess
import struct
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from profile_checkpoint import ProfileStore, CheckpointError, locked, profile_active

CHECK = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
CHAT = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None
ROOT = Path(__file__).resolve().parents[1]


def link_or_copy(source, target):
    try:
        target.symlink_to(source, target_is_directory=source.is_dir())
    except OSError:
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)


def test_compiler(target):
    suffix = ".exe" if os.name == "nt" else ""
    built = ROOT / "out" / ("t_g2" + suffix)
    if not built.exists():
        built = ROOT / "out" / ("pic" + suffix)
    link_or_copy(built, target / ("pic" + suffix))


def unpack(value):
    kind, data = value
    if kind == "t":
        return bytes(data).decode("utf-8")
    if kind == "l":
        return [unpack(x) for x in data]
    if kind == "a":
        return data
    if kind == "m":
        return {unpack(k): unpack(v) for k, v in data}
    if kind == "r":
        return struct.unpack("<d", bytes(data))[0]
    return data


def native_value(output):
    return unpack(json.loads(output.split("pi-state-1\n")[-1].splitlines()[1]))


class Checkpoints(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.profile = self.root / ".pi-profile"
        self.profile.mkdir()
        (self.profile / "active").write_text("1\n")
        (self.root / "out").mkdir()
        self.store = ProfileStore(self.root)

    def test_restore_is_one_generation_including_binary_and_removals(self):
        (self.profile / "state.bin").write_bytes(bytes(range(256)))
        (self.profile / "nested").mkdir()
        (self.profile / "nested" / "fact").write_text("before")
        anchor = self.store.commit(anchor=True)
        (self.profile / "state.bin").write_bytes(b"new")
        (self.profile / "new.txt").write_text("new")
        (self.profile / "nested" / "fact").unlink()
        self.store.commit()
        self.store.restore(anchor)
        self.assertEqual((self.profile / "state.bin").read_bytes(), bytes(range(256)))
        self.assertEqual((self.profile / "nested" / "fact").read_text(), "before")
        self.assertFalse((self.profile / "new.txt").exists())
        self.assertEqual(self.store.read("HEAD"), anchor)

    def test_failed_publication_keeps_previous_generation(self):
        anchor = self.store.commit()
        (self.profile / "later").write_text("uncommitted")
        original = self.store.write
        def broken(name, value):
            if name == "HEAD":
                raise OSError("injected replacement failure")
            return original(name, value)
        with patch.object(self.store, "write", side_effect=broken):
            with self.assertRaises(OSError):
                self.store.commit()
        self.assertEqual(self.store.read("HEAD"), anchor)
        self.store.verify(anchor)

    def test_interrupted_restore_finishes_before_next_session(self):
        (self.profile / "a").write_text("old a")
        (self.profile / "b").write_text("old b")
        anchor = self.store.commit(anchor=True)
        (self.profile / "a").write_text("new a")
        (self.profile / "b").write_text("new b")
        self.store.commit()
        self.store.write("RESTORE", anchor)
        (self.profile / "a").write_text("old a")  # a process stopped halfway through restore
        with self.store.session():
            self.assertEqual((self.profile / "b").read_text(), "old b")
            self.assertEqual((self.profile / "a").read_text(), "old a")
            self.assertFalse((self.store.control / "RESTORE").exists())

    def test_unclean_session_discards_only_uncommitted_changes(self):
        with self.assertRaises(RuntimeError):
            with self.store.session():
                (self.profile / "fact").write_text("committed")
                self.store.commit()
                (self.profile / "fact").write_text("partial")
                raise RuntimeError("process interruption")
        with self.store.session():
            self.assertEqual((self.profile / "fact").read_text(), "committed")

    def test_direct_session_protects_standalone_practice_before_first_turn(self):
        journal = self.profile / "pi_episodes.txt"
        journal.write_bytes(b"original")
        bookmark = self.store.commit(anchor=True)
        journal.write_bytes(b"between sessions")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with self.store.session():
                journal.write_bytes(b"incomplete")
                raise RuntimeError("interrupted")
        with self.store.session():
            self.assertEqual(journal.read_bytes(), b"between sessions")
            self.assertEqual(self.store.read("ANCHOR"), bookmark)
            self.store.restore(bookmark)
            self.assertEqual(journal.read_bytes(), b"original")

    def test_unchanged_checkpoints_reuse_the_committed_generation(self):
        first = self.store.commit()
        with patch("os.link") as link:
            self.assertEqual(first, self.store.commit(anchor=True))
            link.assert_not_called()
        self.assertEqual(len(list((self.store.control / "generations").iterdir())), 1)

    def test_same_size_rewrites_are_checked_even_if_timestamp_is_restored(self):
        path = self.profile / "sensor.bin"
        path.write_bytes(b"a" * 131072)
        original = path.stat()
        first = self.store.commit()
        path.write_bytes(b"b" * original.st_size)
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        with patch("os.link", side_effect=OSError("no hard links")):
            second = self.store.commit()
        self.assertNotEqual(first, second)
        target, _ = self.store.verify(second)
        (target / "files" / path.name).write_bytes(b"c" * original.st_size)
        with self.assertRaises(CheckpointError):
            self.store.commit()

    def test_corruption_is_rejected_before_any_profile_change(self):
        anchor = self.store.commit()
        target, _ = self.store.verify(anchor)
        (target / "files" / "active").write_text("corrupt")
        (self.profile / "sentinel").write_text("kept")
        with self.assertRaises(CheckpointError):
            self.store.restore(anchor)
        self.assertEqual((self.profile / "sentinel").read_text(), "kept")
        self.assertFalse((self.store.control / "RESTORE").exists())

    def test_live_writer_blocks_snapshot_and_restore(self):
        anchor = self.store.commit()
        lock = self.store.control / "writers" / "busy.lock"
        with locked(lock):
            with self.assertRaises(CheckpointError):
                self.store.commit()
            with self.assertRaises(CheckpointError):
                self.store.restore(anchor)
        self.store.restore(anchor)

    def test_children_use_the_leased_root_even_when_caller_has_a_profile(self):
        other = self.root / "other"
        caller = other / ".pi-profile"
        caller.mkdir(parents=True)
        (caller / "active").write_bytes(b"1\n")
        (caller / "lesson").write_bytes(b"foreign")
        (self.profile / "lesson").write_bytes(b"local")
        code = ("from pathlib import Path; import sys; p = Path('.pi-profile'); "
                "(p / sys.argv[1]).write_bytes((p / 'lesson').read_bytes())")
        previous = Path.cwd()
        try:
            os.chdir(other)
            with self.store.session():
                for name, run in (("chat", self.store.run_chat), ("worker", self.store.worker)):
                    self.assertEqual(run([sys.executable, "-c", code, name]), 0)
                    self.assertFalse((caller / name).exists())
                    self.assertEqual((self.profile / name).read_bytes(), b"local")
        finally:
            os.chdir(previous)
        _, meta = self.store.verify(self.store.read("HEAD"))
        self.assertIn("chat", meta["files"])
        self.assertIn("worker", meta["files"])

    def test_missing_marker_cannot_send_a_live_session_to_standalone_storage(self):
        marker = self.profile / "active"
        with self.store.session():
            parent = self.store.read("HEAD")
            marker.unlink()
            try:
                for run in (self.store.run_chat, self.store.worker):
                    with self.assertRaisesRegex(CheckpointError, "profile marker"):
                        run([sys.executable, "-c", "pass"])
                with self.assertRaisesRegex(CheckpointError, "profile marker"):
                    self.store.commit()
                self.assertEqual(self.store.read("HEAD"), parent)
            finally:
                marker.write_bytes(b"1\n")

    def assert_profile_blocked(self):
        head = self.store.read("HEAD")
        for operation in (lambda: profile_active(self.root), self.store.commit,
                          lambda: self.store.restore(head)):
            with self.assertRaises(CheckpointError):
                operation()
        if CHAT:
            result = subprocess.run([CHAT, "ask", "Tom is Bob's parent."], cwd=self.root,
                                    timeout=30, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0, result.stdout)
            for folder in (self.profile, self.root / "out"):
                self.assertFalse((folder / "chat_facts.txt").exists())
                self.assertFalse((folder / "pi_chat.state").exists())
        self.assertEqual(self.store.read("HEAD"), head)

    def test_expired_session_cannot_become_standalone(self):
        with self.store.session():
            expired = os.environ["PI_SESSION_TOKEN"]
        self.assertTrue(profile_active(self.root))
        with patch.dict(os.environ, PI_SESSION_TOKEN=expired):
            self.assert_profile_blocked()
            (self.profile / "active").unlink()
            self.assert_profile_blocked()
        self.assertFalse(profile_active(self.root))

    def test_pending_restore_blocks_readers_until_recovery(self):
        head = self.store.commit()
        self.store.write("RESTORE", head)
        (self.profile / "partial").write_text("unfinished")
        self.assert_profile_blocked()
        with self.store.session():
            self.assertTrue(profile_active(self.root))
            self.assertFalse((self.profile / "partial").exists())

    def test_truncated_session_with_matching_token_is_not_a_lease(self):
        self.store.commit()
        (self.store.control / "SESSION").write_bytes(b'{"token":"old"')
        with patch.dict(os.environ, PI_SESSION_TOKEN="old"):
            self.assert_profile_blocked()

    def test_linked_profile_marker_is_not_a_local_profile(self):
        self.store.commit()
        marker = self.profile / "active"
        external = self.root / "external"
        marker.rename(external)
        try:
            marker.symlink_to(external)
        except OSError as exc:
            self.skipTest(str(exc))
        self.assert_profile_blocked()
        external.unlink()
        self.assert_profile_blocked()

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_foreign_chat_cannot_publish_before_its_first_commit(self):
        link_or_copy(ROOT / "tools", self.root / "tools")
        with self.store.session():
            head = self.store.read("HEAD")
            for token in (None, "another-session"):
                with self.subTest(token=token), patch.dict(os.environ):
                    if token is None:
                        os.environ.pop("PI_SESSION_TOKEN")
                    else:
                        os.environ["PI_SESSION_TOKEN"] = token
                    for operation in (lambda: profile_active(self.root), self.store.commit,
                                      lambda: self.store.restore(head)):
                        with self.assertRaisesRegex(CheckpointError, "Start Pi through"):
                            operation()
                    result = subprocess.run([CHAT, "ask", "Tom is Bob's parent."], cwd=self.root,
                                            timeout=30, capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse((self.profile / "chat_facts.txt").exists())
                    self.assertFalse((self.profile / "pi_chat.state").exists())
                    self.assertEqual(self.store.read("HEAD"), head)
            subprocess.check_output([CHAT, "ask", "Ada is Bob's parent."], cwd=self.root, timeout=30)
            self.assertIn("Ada", (self.profile / "chat_facts.txt").read_text())

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_native_and_python_readers_select_the_same_root(self):
        marker = self.profile / "active"
        lesson = " is Bob's parent.\nBob is Ann's parent."
        for folder, name in [(self.profile, "Ada"), (self.root / "out", "Tom")]:
            (folder / "chat_facts.txt").write_text(name + lesson)

        def ask():
            return subprocess.run([CHAT, "ask", "Who is Ann's grandparent?"], cwd=self.root,
                                  timeout=30, capture_output=True, text=True)

        for value in (b"1", b"1\n", b"1\r\n"):
            marker.write_bytes(value)
            self.assertTrue(profile_active(self.root))
            self.assertEqual(ask().stdout.strip(), "Ada is Ann's grandparent.")
        marker.unlink()
        self.assertFalse(profile_active(self.root))
        self.assertEqual(ask().stdout.strip(), "Tom is Ann's grandparent.")
        for value in (b"", b"0", b"1\r\nextra", None):
            with self.subTest(value=value):
                if value is None:
                    marker.unlink()
                    self.store.write("SESSION", {"token": "interrupted"})
                else:
                    marker.write_bytes(value)
                with self.assertRaisesRegex(CheckpointError, "profile marker"):
                    profile_active(self.root)
                result = ask()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("profile marker", result.stdout + result.stderr)

    def test_worker_process_holds_a_lease_until_it_exits(self):
        with self.store.session():
            ready = self.root / "ready"
            program = "from pathlib import Path; import time; Path('ready').write_text('1'); time.sleep(1)"
            worker = subprocess.Popen([sys.executable, ROOT / "tools/profile_checkpoint.py", "worker", sys.executable, "-c", program], cwd=self.root)
            try:
                deadline = time.monotonic() + 5
                while not ready.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(ready.exists())
                with self.assertRaises(CheckpointError):
                    self.store.commit()
                self.assertEqual(worker.wait(timeout=5), 0)
                self.store.commit()
            finally:
                if worker.poll() is None:
                    worker.kill()
                    worker.wait()

    def test_worker_supervisor_crash_cannot_unlock_a_live_child(self):
        with self.store.session():
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], cwd=self.root)
            claim = self.store.control / "writers" / "orphan.json"
            (self.store.control / "writers" / "orphan.lock").touch()
            claim.write_text(json.dumps({"pid": child.pid}))
            try:
                with self.assertRaises(CheckpointError):
                    self.store.commit()
            finally:
                child.terminate()
                child.wait(timeout=5)
            self.store.commit()
            self.assertFalse(claim.exists())

    def test_launcher_crash_does_not_allow_restore_over_surviving_chat(self):
        self.store.commit()
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], cwd=self.root)
        self.store.write("SESSION", {"token":"old", "child_state":"running", "child_pid":child.pid})
        initialized = []
        try:
            with self.assertRaises(CheckpointError):
                with self.store.session(lambda: initialized.append(True)):
                    self.fail("restored over live native Pi")
            self.assertEqual(initialized, [])
        finally:
            child.terminate()
            child.wait(timeout=5)
        with self.store.session():
            self.assertEqual(self.store.run_chat([sys.executable,"-c","pass"]), 0)
            self.assertEqual(self.store.read("SESSION")["child_state"], "done")

    def test_launch_receipt_must_match_before_recovery(self):
        self.store.commit()
        self.store.write("SESSION", {"token": "old", "child_state": "starting", "launch": "new"})
        for launch in (None, "old", "new"):
            if launch:
                self.store.write("CHAT_CHILD", {"launch": launch, "pid": os.getpid()})
            reason = "still running" if launch == "new" else "during process launch"
            with self.assertRaisesRegex(CheckpointError, reason):
                with self.store.session():
                    self.fail("recovered an unconfirmed or live process")
        exited = subprocess.Popen([sys.executable, "-c", "pass"])
        self.assertEqual(exited.wait(timeout=10), 0)
        self.store.write("CHAT_CHILD", {"launch": "new", "pid": exited.pid})
        with self.store.session():
            self.assertFalse((self.store.control / "CHAT_CHILD").exists())
            # A native reader on Windows can deny replacement of SESSION
            # from the instant it starts until the launcher has joined it.
            with patch.object(self.store, "write", wraps=self.store.write) as publish:
                self.assertEqual(self.store.run_chat([sys.executable, "-c", "pass"]), 0)
            self.assertEqual([call.args[0] for call in publish.call_args_list],
                             ["SESSION", "CHAT_CHILD", "SESSION"])
            self.assertFalse((self.store.control / "CHAT_CHILD").exists())

    def test_second_launcher_is_excluded_and_symlinks_are_rejected(self):
        with self.store.session():
            with self.assertRaises(CheckpointError):
                with ProfileStore(self.root).session():
                    self.fail("second session entered")
        if os.name != "nt":
            (self.profile / "outside").symlink_to(self.root / "out", target_is_directory=True)
            with self.assertRaises(CheckpointError):
                self.store.commit()

    def test_recovery_revokes_old_worker_token_before_initialization(self):
        self.store.commit()
        self.store.write("SESSION", {"token":"stopped", "child_state":"done"})
        def initialize():
            env = dict(os.environ, PI_SESSION_TOKEN="stopped")
            r = subprocess.run([sys.executable, ROOT / "tools/profile_checkpoint.py", "worker",
                                sys.executable, "-c", "from pathlib import Path; Path('.pi-profile/late').write_text('bad')"],
                               cwd=self.root, env=env, text=True, capture_output=True, timeout=10)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("Start Pi through ./pi", r.stderr)
            self.assertFalse((self.profile / "late").exists())
        with self.store.session(initialize):
            self.assertFalse((self.profile / "late").exists())

    def native(self, *args):
        r = subprocess.run([CHECK, *map(str, args)], cwd=self.root, capture_output=True, text=True, timeout=90)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-1000:])
        return r.stdout

    @unittest.skipUnless(CHECK, "native executable not supplied")
    def test_native_codec_and_torn_state(self):
        path = self.root / "state"
        self.assertEqual(self.native("codec", path).strip(), "1")
        self.native("day", path)
        path.write_bytes(path.read_bytes()[:-3])
        r = subprocess.run([CHECK, "resume", path], cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("digest mismatch", r.stdout + r.stderr)

    @unittest.skipUnless(CHECK, "native executable not supplied")
    def test_mid_life_host_restart_equals_uninterrupted_run(self):
        direct = native_value(self.native("host", self.root / "direct.state"))
        split = self.root / "split.state"
        self.native("day", split)
        resumed = native_value(self.native("resume", split))
        self.assertEqual(direct, resumed)
        expected = native_value((self.root / "direct.state").read_text())["state"]
        actual = native_value(split.read_text())["state"]
        for key in list(actual):
            if key.startswith("checkpoint_"):
                actual.pop(key)
        self.assertEqual(expected, actual)  # includes scheduler, dreams, failures, and counters
        # A completed run continues at day 3 instead of resetting the schedule.
        more = native_value(self.native("resume", split))
        self.assertGreater(more["triggers"]["predictions"], resumed["triggers"]["predictions"])
        self.assertIn("day 3", more["out"])

    @unittest.skipUnless(CHECK, "native executable not supplied")
    def test_failed_task_schedule_survives_restart(self):
        direct = native_value(self.native("failhost", self.root / "fail-direct.state"))
        split = self.root / "fail-split.state"
        self.native("failday", split)
        saved = native_value(split.read_text())
        self.assertTrue(saved["state"]["nstate"]["failures"])
        resumed = native_value(self.native("failresume", split))
        self.assertEqual(direct, resumed)

    @unittest.skipUnless(CHECK, "native executable not supplied")
    def test_retry_closures_are_reconstructed_from_task_names(self):
        path = self.root / "retry.state"
        self.native("retryday", path)
        self.assertEqual(native_value(path.read_text())["state"]["nearmiss"], [["numbers", "x^2"]])
        self.native("failresume", path)
        state = native_value(path.read_text())["state"]
        self.assertEqual(state["nearmiss"], [])
        self.assertEqual(state["task_tried"]["x^2"], 2)

    @unittest.skipUnless(CHECK, "native executable not supplied")
    def test_genome_changes_wait_until_a_completed_run_boundary(self):
        path = self.root / "genome.state"
        self.native("day", path)
        unfinished = subprocess.run([CHECK,"newgenome",path], cwd=self.root, text=True, capture_output=True, timeout=30)
        self.assertNotEqual(unfinished.returncode, 0)
        self.assertIn("unfinished checkpoint genome changed", unfinished.stdout + unfinished.stderr)
        self.native("resume", path)
        changed = native_value(self.native("newgenome", path))
        self.assertIn("day 3", changed["out"])
        self.assertIn("x^2", changed["episodes"])

    @unittest.skipUnless(CHECK, "native executable not supplied")
    def test_complete_state_still_requires_verified_real_memories(self):
        path = self.root / "invalid.state"
        self.native("invalid", path)
        r = subprocess.run([CHECK,"resume",path], cwd=self.root, text=True, capture_output=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        result = native_value(r.stdout)
        self.assertNotIn("x^2", result["episodes"])
        self.assertIn("withdrew 1 checkpoint memories", result["out"])
        restored = native_value(path.read_text())["state"]
        self.assertNotIn("x^2", restored["task_tried"])
        self.assertEqual(restored["tried"]["numbers"], 0)

    @unittest.skipUnless(CHECK, "native executable not supplied")
    def test_independent_checks_cannot_publish_inside_the_profile_or_history(self):
        for mode, path in (("codec", self.root / "out/cognition.txt"),
                           ("day", self.store.control / "HEAD"),
                           ("host", self.profile / "pi_mind.state"),
                           ("driver", self.profile / "pi_softwell.swssd"),
                           ("driver-resume", self.profile / "pi_softwell.swssd")):
            with self.subTest(mode=mode):
                path.write_bytes(b"preserve this record")
                result = subprocess.run([CHECK, mode, path], cwd=self.root, capture_output=True,
                                        text=True, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("invalid experiment checkpoint path", result.stdout + result.stderr)
                self.assertEqual(path.read_bytes(), b"preserve this record")

    @unittest.skipUnless(CHECK, "native executable not supplied")
    def test_real_softwell_image_continues_the_learning_schedule(self):
        image = self.profile / "pi_softwell.swssd"
        trial = self.root / "trial.swssd"

        def run_image(mode):
            # Only the profile owner installs the completed trial image.
            with self.store.session():
                if mode == "driver-resume":
                    shutil.copyfile(image, trial)
                result = native_value(self.native(mode, trial))
                trial.replace(image)
                return result

        first = run_image("driver")
        self.assertEqual(first["day"], 2)
        anchor = self.store.commit(anchor=True)
        resumed = run_image("driver-resume")
        self.assertEqual(resumed["day"], 4)
        host_path = self.root / "host3.state"
        self.native("host3", host_path)
        host = native_value(host_path.read_text())["state"]
        for key in ["episodes","task_tried","task_won","seed","dreamt","rot","next_at","progress","lp","fcounts","sigcounts","work","nstate"]:
            self.assertEqual(host[key], resumed["state"][key], key)
        # The same profile rollback also rewinds the actual saved machine image.
        self.store.restore(anchor)
        replay = run_image("driver-resume")
        self.assertEqual(resumed, replay)

    @unittest.skipUnless(CHECK, "native executable not supplied")
    def test_live_machine_process_prevents_image_replacement(self):
        image = self.root / "busy.swssd"
        image.write_bytes(b"previous complete image")
        self.assertEqual(self.native("busyimage", image).strip(), "0")
        self.assertEqual(image.read_bytes(), b"previous complete image")

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_interrupted_rollback_stops_chat_until_recovery(self):
        scripts = self.root / "tools"
        scripts.mkdir()
        coordinator = scripts / "profile_checkpoint.py"
        shutil.copy2(ROOT / "tools/profile_checkpoint.py", coordinator)
        with self.store.session():
            r = subprocess.run([CHAT], cwd=self.root, input="Tom is Bob's parent.\nCheckpoint Pi\n",
                               text=True, capture_output=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        source = coordinator.read_text()
        call = "            self._restore(pointer)"
        self.assertEqual(source.count(call), 1)
        for point in ["during", "after"]:
            with self.subTest(failure=point):
                prefix = call if point == "after" else "            (self.profile / 'torn').write_text('partial')"
                coordinator.write_text(source.replace(call, prefix + "\n            raise OSError('injected restore interruption')"))
                self.store.write("SESSION", {"token":"fault", "child_state":"done"})
                r = subprocess.run([CHAT], cwd=self.root, input="Rollback Pi\nAda is Bo's parent.\n",
                                   env=dict(os.environ, PI_SESSION_TOKEN="fault"),
                                   text=True, capture_output=True, timeout=30)
                try:
                    self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
                    self.assertNotIn("Ada", (self.profile / "chat_facts.txt").read_text())
                finally:
                    with self.store.session():
                        self.assertFalse((self.profile / "torn").exists())
                        self.assertIn("Tom", (self.profile / "chat_facts.txt").read_text())

    def install_launcher(self):
        # Keep this fixture's sources stable across restarts. The launcher
        # checks their timestamps on every call, even with a test binary.
        for name in ["tools", "src", "examples"]:
            shutil.copytree(ROOT / name, self.root / name)
        shutil.copy2(ROOT / "pi", self.root / "pi")
        binary = self.root / "out" / ("pi-chat.exe" if os.name == "nt" else "pi-chat")
        shutil.copy2(CHAT, binary)
        os.utime(binary, None)  # fixture already supplies the freshly compiled chat

    def launch(self, *args, turns=(), timeout=30):
        r = subprocess.run([sys.executable, self.root / "pi", *args], cwd=self.root,
                           input="".join(t + "\n" for t in turns), text=True, capture_output=True, timeout=timeout)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("Checkpoint unavailable", r.stdout)
        self.assertFalse((self.store.control / "SESSION").exists())
        return r.stdout

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_recovery_never_reimports_a_standalone_trial(self):
        self.install_launcher()
        fact = " is Bob's parent.\nBob is Ann's parent."
        self.launch(turns=["Ada is Bob's parent.", "Bob is Ann's parent.", "Checkpoint Pi"])
        out = self.root / "out"
        (out / "chat_facts.txt").write_text("Tom" + fact)
        with sqlite3.connect(out / "repair_history.sqlite") as db:
            db.execute("CREATE TABLE alternate (id INTEGER)")
        db.close()
        # Simulate a lost working directory with an intact checkpoint store.
        self.profile.rename(self.root / "moved")
        self.assertEqual(self.launch("ask", "Who is Ann's grandparent?").strip(),
                         "Ada is Ann's grandparent.")
        repair = self.profile / "repair_history.sqlite"
        self.assertFalse(repair.exists())
        repair.write_bytes(b"later")
        self.launch("ask", "Rollback Pi")
        self.assertFalse(repair.exists())
        self.launch("ask", "Checkpoint status")
        self.assertFalse(repair.exists())
        script = "from tools.repair_memory import repair_history; print(repair_history().exists())"
        answer = subprocess.check_output([sys.executable, "-c", script], cwd=self.root, text=True)
        self.assertEqual(answer.strip(), "False")

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_first_managed_generation_includes_legacy_repair_history(self):
        self.install_launcher()
        name = "repair_history.sqlite"
        db = sqlite3.connect(self.root / "out" / name)
        self.addCleanup(db.close)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE comparisons (observed INTEGER)")
        db.execute("INSERT INTO comparisons VALUES (17)")
        db.commit()
        self.launch("ask", "Checkpoint status")
        target, meta = self.store.verify(self.store.read("ANCHOR"))
        self.assertIn(name, meta["files"])
        self.assertEqual((target / "files" / name).read_bytes(), (self.profile / name).read_bytes())
        imported = sqlite3.connect(self.profile / name)
        self.addCleanup(imported.close)
        self.assertEqual(imported.execute("SELECT * FROM comparisons").fetchall(), [(17,)])

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_first_launch_carries_standalone_discovery_and_policy_evidence(self):
        self.install_launcher()
        (self.profile / "active").unlink()
        self.profile.rmdir()
        out = self.root / "out"
        test_compiler(out)
        discovery = subprocess.check_output([CHAT, "ask", "Investigate on your own"],
                                            cwd=self.root, text=True, timeout=120)
        self.assertIn("after checking six reserved inputs", discovery)
        query = "Use discovery on 2"
        before = subprocess.check_output([CHAT, "ask", query], cwd=self.root, text=True, timeout=60)
        self.assertIn("at 2 = ", before)
        # The launcher copies native evidence as bytes. It must neither
        # issue verdicts nor carry a worker lease into the new profile.
        records = ("pi.genome", "pi.genome.prev", "pi.genome.improve", "pi_deploy.txt",
                   "pi_locked.txt", "pi_trace_seq.txt", "pi_trace_1.trace", "self.mem",
                   "pi_own_programs.txt", "pi_own_programs_translated.txt")
        for name in (*records, "pi_deploy.lock", "pi_jobs.txt", "pi_trace_debug.trace"):
            (out / name).write_bytes(name.encode() + b"\n")
        self.assertEqual(self.launch("ask", query), before)
        generation, first = self.store.verify(self.store.read("ANCHOR"))
        for name in (*records, "investigations.txt", "pi_compiles.txt"):
            self.assertIn(name, first["files"])
            self.assertEqual((generation / "files" / name).read_bytes(), (out / name).read_bytes())
        for name in ("pi_deploy.lock", "pi_jobs.txt", "pi_trace_debug.trace"):
            self.assertFalse((self.profile / name).exists())
        (out / "investigations.txt").write_bytes(b"")
        self.assertEqual(self.launch("ask", query), before)

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_standalone_facts_and_cancellation_survive_managed_wake(self):
        self.install_launcher()
        prompt = "What is product of nells on 2,3?"
        first = self.launch(turns=["Tom is Bob's parent.", "The sum of nells for 2 and 3 is 10.",
                                   "Checkpoint Pi"])
        self.assertIn(prompt, first)
        direct = subprocess.check_output([CHAT], cwd=self.root, text=True, timeout=30,
                                         input="Bob is Ann's parent.\ncancel\n")
        self.assertIn("Question cancelled.", direct)
        paths = [self.profile / name for name in ("chat_facts.txt", "chat_questions.txt", "chat_lessons.txt")]
        saved = [p.read_bytes() for p in paths]
        # Crash after the launcher has opened this existing profile but
        # before the native process has committed a single managed turn.
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            with self.store.session(lambda: None):
                paths[0].write_bytes(b"partial")
                raise RuntimeError("interruption")
        query = "Who is Ann's grandparent?"
        reopened = self.launch(turns=[query, "24"])
        self.assertIn("Tom is Ann's grandparent.", reopened)
        self.assertNotIn(prompt, reopened)
        self.assertEqual([p.read_bytes() for p in paths], saved)
        self.assertIn("Tom is Ann's grandparent.", self.launch("ask", query))
        self.launch("ask", "Rollback Pi")
        self.assertNotIn("Bob is Ann's parent.", paths[0].read_text())
        self.assertIn(prompt, self.launch(turns=["24"]))
        self.assertIn("384.", self.launch("ask", "What's the product of nells for 2, 4, and 6?"))

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_run_program_ask_uses_the_active_dialogue_and_checkpoint(self):
        self.install_launcher()
        query = "Who is Ann's grandparent?"
        self.assertIn("Usage: pi ask QUESTION", self.launch("ask", "run program ask"))
        reply = self.launch(turns=[
            "Tom is Bob's parent.", "Run program ASK | Bob is | Ann's parent.", query,
            "Run program ask | The sum of nells for 2 and 3 is 10.",
            "What do you need?", "24",
            "Run program ask | What is the product of nells for 2 and 3?", "Checkpoint Pi",
        ])
        self.assertIn("Tom is Ann's grandparent.", reply)
        self.assertEqual(reply.count("What is product of nells on 2,3?"), 2)
        self.assertIn("product is 24", self.launch("ask", "Why?"))
        self.assertIn("after reduction", self.launch("ask", "No, it should be 12."))
        self.assertIn("40.", self.launch("ask", "What is the product of nells for 4 and 5?"))
        self.assertIn("restored", self.launch("ask", "run program ask | Rollback Pi"))
        self.assertIn("product is 24", self.launch("ask", "Why?"))
        self.assertIn("Tom is Ann's grandparent.", self.launch("ask", query))

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_run_program_ask_shares_standalone_facts_and_questions(self):
        self.install_launcher()
        reply = subprocess.check_output([CHAT], cwd=self.root, text=True, timeout=30, input=(
            "Tom is Bob's parent.\nRun program ask | Bob is Ann's parent.\n"
            "Who is Ann's grandparent?\nThe sum of nells for 2 and 3 is 10.\n"
            "Run program ask | 24\nWhat do you need?\n"
            "What is the product of nells for 3 and 4?\n"))
        self.assertIn("Tom is Ann's grandparent.", reply)
        self.assertIn("no pending", reply)
        self.assertIn("48.", reply)
        self.assertIn("Tom is Ann's grandparent.", self.launch("ask", "Who is Ann's grandparent?"))

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_running_heed_can_settle_a_question_in_the_same_chat(self):
        self.install_launcher()
        test_compiler(self.root / "out")
        # A different measurement settles the law before Pi asks again.
        reply = self.launch(turns=[
            "The sum of nells for 2 and 3 is 10.",
            "run program heed | memory | .pi-profile/chat_lessons.txt | teach | product of nells | 3,4 | 48",
            "What do you need?", "12",
        ], timeout=120)
        self.assertIn("Learned nells", reply)
        self.assertEqual(reply.count("What is product of nells on 2,3?"), 1)
        self.assertIn("no pending", reply)
        self.assertNotIn("2,3 12", (self.profile / "chat_lessons.txt").read_text())
        self.assertIn("24.", self.launch("ask", "What is the product of nells for 2 and 3?"))

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_direct_teaching_supersedes_only_the_affected_followup(self):
        self.install_launcher()
        path = self.profile / "chat_lessons.txt"
        def teach(word, value):
            subprocess.check_output([CHAT, "memory", path, "teach", "product of " + word, "2,3", value],
                                    cwd=self.root, text=True, timeout=30)

        self.launch("ask", "The sum of nells for 2 and 3 is 10.")
        teach("nells", "24")
        saved = path.read_bytes()
        self.assertIn("no pending", self.launch("ask", "What do you need?"))
        self.launch("ask", "12")
        self.assertEqual(path.read_bytes(), saved)
        question = "What is the product of nells for 2 and 3?"
        self.assertIn("24.", self.launch(turns=[question, "Checkpoint Pi"]))
        teach("ravels", "24")
        self.assertIn("product is 24", self.launch("ask", "Why?"))
        teach("nells", "12")
        corrected = path.read_bytes()
        self.assertIn("Which result?", self.launch("ask", "No, it should be 24."))
        self.assertEqual(path.read_bytes(), corrected)
        self.assertIn("12.", self.launch("ask", question))
        self.launch("ask", "Rollback Pi")
        self.assertEqual(path.read_bytes(), saved)
        self.assertIn("product is 24", self.launch("ask", "Why?"))

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_launcher_recovers_then_starts_native_chat(self):
        self.install_launcher()
        self.launch("ask", "Tom is Bob's parent.")
        self.launch("ask", "Bob is Ann's parent.")
        anchor = self.store.read("HEAD")
        # Simulate a stopped session with an incomplete native state file.
        self.store.write("SESSION", {"token":"interrupted", "child_state":"done"})
        (self.profile / "pi_chat.state").write_text("incomplete")
        self.assertIn("Tom is Ann's grandparent.", self.launch("ask", "Who is Ann's grandparent?"))
        self.store.verify(anchor)
        self.store.verify(self.store.read("HEAD"))

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_launcher_resumes_pending_observation_after_restart_and_rollback(self):
        self.install_launcher()
        question = "Plan goal 1 using events on"
        self.assertIn("before any events?", self.launch("ask", question))
        self.assertIn("before any events?", self.launch(turns=["What do you need?", "Checkpoint Pi"]))
        self.assertIn("Plan cleared.", self.launch("ask", "Cancel plan"))
        self.assertIn("Pi restored its checkpoint", self.launch("ask", "Rollback Pi"))
        self.assertIn("after on?", self.launch("ask", "outcome 0"))
        self.assertIn("after on on?", self.launch(turns=["1"]))
        self.assertEqual(self.launch("ask", "1").strip(), "plan on")
        self.assertIn("no pending goal", self.launch("ask", "What do you need?"))

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_launcher_grid_rollback_restores_the_procedure_and_its_study(self):
        self.install_launcher()
        search = self.profile / "grid_search.state"
        study = self.profile / "grid_table_rentals.state"
        query = "Predict grid rentals | maple friday"
        first = self.launch(turns=["Learn grid search from studio", "Checkpoint Pi"])
        self.assertIn("Promoted grid search generation 1.", first)
        self.assertIn("Pi checkpoint saved", first)
        parent = search.read_bytes()

        def learn_and_study():
            output = self.launch(turns=["Learn grid search from lofts", "Study grid rentals"])
            self.assertIn("Promoted grid search generation 2.", output)
            self.assertIn("Verified grid rentals", output)
            self.assertIn("Estimated 67 credits.", self.launch("ask", query))
            return search.read_bytes(), study.read_bytes()

        trained = learn_and_study()
        self.assertIn("Pi restored its checkpoint", self.launch("ask", "Rollback Pi"))
        self.assertEqual(search.read_bytes(), parent)
        self.assertFalse(study.exists())
        self.assertIn("without a current study", self.launch("ask", query))
        self.assertEqual(learn_and_study(), trained)

        # A procedure-only rollback leaves the later study on disk. It must
        # remain unusable until the whole profile has its matching procedure.
        self.assertIn("Pi checkpoint saved", self.launch("ask", "Checkpoint Pi"))
        self.assertIn("Restored grid search generation 1.", self.launch("ask", "Rollback grid search"))
        self.assertEqual(study.read_bytes(), trained[1])
        self.assertIn("without a current study", self.launch("ask", query))
        self.assertIn("Pi restored its checkpoint", self.launch("ask", "Rollback Pi"))
        self.assertEqual((search.read_bytes(), study.read_bytes()), trained)
        self.assertIn("Estimated 67 credits.", self.launch("ask", query))

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_launcher_recovery_keeps_only_acknowledged_turns(self):
        # No profile_checkpoint.py command in this working directory. Normal
        # commits must go through the live launcher and wait for its reply.
        script = """
import sys
sys.path.insert(0, sys.argv[1])
from profile_checkpoint import CheckpointError, ProfileStore
store = ProfileStore(".")
with store.session():
    commit = store.commit
    def save():
        pointer = commit()
        def broken():
            raise CheckpointError("injected failure")
        store.commit = broken
        return pointer
    store.commit = save
    sys.exit(store.run_chat([sys.argv[2]]))
"""
        r = subprocess.run([sys.executable, "-c", script, ROOT / "tools", CHAT], cwd=self.root,
                           input="Tom is Bob's parent.\nAda is Bo's parent.\n",
                           text=True, capture_output=True, timeout=30)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("Checkpoint unavailable: injected failure", r.stdout)
        with self.store.session():
            facts = (self.profile / "chat_facts.txt").read_text()
            self.assertIn("Tom", facts)
            self.assertNotIn("Ada", facts)

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_native_chat_rollback_restores_learning_and_dialogue(self):
        link_or_copy(ROOT / "tools", self.root / "tools")
        points = [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]
        pack = [f"Example: pack {a} crates with {b} extras => {(a+b)*b}" for a,b in points]
        ship = [f"Example: ship {a} pallets with {b} bundles => {(a+b)*b+a}" for a,b in points]
        def chat(lines):
            r = subprocess.run([CHAT], cwd=self.root, input="\n".join(lines)+"\n", text=True, capture_output=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertNotIn("Checkpoint unavailable", r.stdout)
            return r.stdout
        with self.store.session():
            learned = chat(["Tom is Bob's parent.","Bob is Ann's parent."] + pack + ["pack 11 crates with 7 extras?", "Checkpoint Pi"])
            self.assertIn("Pi checkpoint saved", learned)
            changed = chat(ship + ["ship 11 pallets with 7 bundles?", "Cognition status", "Ada is Bo's parent."])
            self.assertIn("Solver generation: 2", changed)
            restored = chat(["Rollback Pi", "Cognition status", "pack 13 crates with 8 extras?", "Who is Ann's grandparent?"])
            self.assertIn("Solver generation: 1", restored)
            self.assertIn("168", restored)
            self.assertIn("Pi restored its checkpoint", restored)
            self.assertIn("Tom is Ann's grandparent.", restored)
            self.assertNotIn("Ada", (self.profile / "chat_facts.txt").read_text())
            # The second lesson's observations are rolled back too.
            self.assertNotIn("ship", (self.profile / "demonstrations.txt").read_text())

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_inventory_plan_resumes_an_experiment_and_rolls_back_together(self):
        link_or_copy(ROOT / "tools", self.root / "tools")

        def chat(*turns):
            r = subprocess.run([CHAT], cwd=self.root, input="\n".join(turns)+"\n",
                               text=True, capture_output=True, timeout=60, check=True)
            self.assertNotIn("Checkpoint unavailable", r.stdout)
            return r.stdout

        lessons = [f"Example: mix {i} bags with {i} bins => {2*i*i}" for i in range(1,7)]
        goal = "Using our inventory, find the fewest bags from 1 to 12 for at least 50 batches"
        with self.store.session():
            blocked = chat(*lessons,"Use mix to estimate batches",
                           "We have 10 bags","We have 4 bins",goal,"Checkpoint Pi")
            self.assertIn("candidate programs disagree",blocked)
            self.assertIn("Pi checkpoint saved",blocked)
            self.assertIn("mix 1 bags with 2 bins",chat("What do you need?"))
            done = chat("6","Why?","Remember that result")
            self.assertIn("9 bags, yielding 52 batches",done)
            self.assertIn("You reported 4 bins on hand",done)
            self.assertIn("52 batches",chat("Recall batches"))
            chat("Forget estimate batches","We have 1 bags")
            restored = chat("Rollback Pi","Learned quantities","What do you need?")
            self.assertIn("needs verification",restored)
            self.assertIn("mix 1 bags with 2 bins",restored)
            self.assertIn("9 bags, yielding 52 batches",chat("Discovery answer: 6"))
            self.assertEqual((self.profile/"demonstrations.txt").read_text().count("answer|"),7)

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_neuron_rule_and_pending_feedback_restore_together(self):
        link_or_copy(ROOT / "tools", self.root / "tools")
        log = self.profile / "chat_neuron.log"
        original = b"@curve\n1\n@curve\n0\n"*32
        log.write_bytes(original)

        def chat(*turns):
            r = subprocess.run([CHAT], cwd=self.root, input="\n".join(turns)+"\n",
                               text=True, capture_output=True, timeout=45, check=True)
            self.assertNotIn("Checkpoint unavailable", r.stdout)
            return r.stdout

        with self.store.session():
            self.assertIn("Pi checkpoint saved", chat("Teach curve ramp 0=0 4=4",
                          "Curve ramp at 2", "Neuron trial off", "Checkpoint Pi"))
            # A pending correction survives process exit. Session overrides do not.
            self.assertIn("retired 1", chat("Teach curve ramp 2=2", "Curve ramp at 2",
                          "Teach curve ramp 2=2", "Curve ramp at 2", "Teach curve ramp 2=2",
                          "Neuron evolution"))
            self.assertEqual(log.read_bytes(), original + b"@curve\n0\n"*3)
            restored = chat("Rollback Pi", "Neuron evolution", "Curve ramp at 3")
            self.assertIn("Curve active using last curve", restored)
            self.assertIn("3. Can you check it?", restored)
            self.assertEqual(log.read_bytes(), original)
            muted = chat("Neuron trial off", "Rollback Pi", "Curve ramp at 3")
            self.assertNotIn("check it", muted)

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_circuit_rollback_rebuilds_the_frozen_candidate_before_promotion(self):
        link_or_copy(ROOT / "tools", self.root / "tools")
        log = self.profile / "chat_neuron.log"
        block = "".join(f"@curve\n{a}\n@plan\n{b}\n@stock\n{c}\n@math\n{a^b^c}\n"
                        for a in (0,1) for b in (0,1) for c in (0,1))
        log.write_bytes((block*6).encode("ascii"))

        def chat(*turns):
            r = subprocess.run([CHAT], cwd=self.root, input="\n".join(turns)+"\n",
                               text=True, capture_output=True, timeout=45, check=True)
            return r.stdout

        with self.store.session():
            report = chat("Neuron evolution","Checkpoint Pi")
            self.assertIn("Math circuit validating 16/32",report)
            self.assertIn("Pi checkpoint saved",report)
            log.write_bytes((block*8).encode("ascii"))
            promoted = chat("Neuron evolution")
            self.assertIn("Math circuit active",promoted)
            restored = chat("Rollback Pi","Neuron evolution")
            self.assertIn("Pi restored its checkpoint",restored)
            self.assertIn("Math circuit validating 16/32",restored)
            self.assertNotIn("Math circuit active",restored)
            self.assertEqual(log.read_text(),block*6)
            log.write_bytes((block*8).encode("ascii"))
            self.assertEqual(chat("Neuron evolution"),promoted)

            points = [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]
            lessons = [f"Example: pack {a} crates with {b} extras => {(a+b)*b}" for a,b in points]
            ask = "Using our inventory, how many parcels?"
            result = chat(*lessons,"Use pack to estimate parcels","We have 7 extras",
                          "We have 11 crates",ask,"Checkpoint Pi")
            self.assertIn("Can you check the result?",result)
            confirmed = chat("Example: pack 11 crates with 7 extras => 126",ask)
            self.assertNotIn("Can you check",confirmed)
            self.assertEqual(log.read_text(),block*8+"@math\n0\n")
            self.assertIn("Can you check the result?",chat("Rollback Pi",ask))
            self.assertEqual(log.read_text(),block*8)
            # A later direct question can supersede an unanswered estimate.
            latest = chat("We have 13 crates",ask,"Example: pack 13 crates with 7 extras => 140")
            self.assertIn("Estimated 140 parcels",latest)
            self.assertEqual(log.read_text(),block*8+"@math\n0\n")

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_curve_arrays_and_prediction_context_survive_restart(self):
        link_or_copy(ROOT / "tools", self.root / "tools")
        with self.store.session():
            for lines in ["Teach curve ramp 0=0 10=10\nCurve ramp at 5\nCheckpoint Pi\n",
                          "Curve ramp at 6\nTeach curve ramp 6=6\nRollback Pi\nCurve ramp at 6\n"]:
                r = subprocess.run([CHAT], cwd=self.root, input=lines, text=True, capture_output=True, timeout=30)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertNotIn("Checkpoint unavailable", r.stdout)
            self.assertIn("6", r.stdout)
            self.assertNotIn("6=6", (self.profile / "chat_curve_ramp.txt").read_text())
            saved = native_value((self.profile / "pi_chat.state").read_text())
            self.assertEqual(saved["curve_cache"][2][0], [0, 10])
            self.assertEqual(saved["neuron_curve_prediction"][1], "6")

    def curiosity_world(self):
        for name in ["tools","src"]:
            link_or_copy(ROOT/name,self.root/name)
        shutil.copytree(ROOT/"examples",self.root/"examples")
        test_compiler(self.root/"out")
        (self.profile/"pi.genome").write_text(
            "days 1\nattempts 1\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        return self.root/"examples/native/measurements"

    def dialogue(self,*turns):
        r = subprocess.run([CHAT],cwd=self.root,input="\n".join(turns)+"\n",
                           text=True,capture_output=True,timeout=120,check=True)
        self.assertNotIn("Checkpoint unavailable",r.stdout)
        self.assertNotIn("failed (exit",r.stdout)
        return r.stdout

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_rollback_discards_later_search_tuning_but_keeps_its_lessons(self):
        self.curiosity_world()
        names = ("loom", "dryer", "furnace", "spinner", "weaver", "roller", "polisher")
        policy = self.profile/"transition_search.state"
        with self.store.session():
            self.dialogue(*("Study transitions for "+name for name in names), "Checkpoint Pi")
            records = {name: (self.profile/f"cost_{name}.state").read_bytes() for name in names}
            output = self.dialogue("Tune transition search")
            self.assertEqual(policy.exists(), "Tuned transition search." in output)
            self.dialogue("Study transitions for lathe", "Rollback Pi")
            self.assertFalse(policy.exists())
            self.assertFalse((self.profile/"cost_lathe.state").exists())
            self.assertIn("Default transition search", self.dialogue("Transition search"))
            for name in names:
                self.assertEqual(records[name], (self.profile/f"cost_{name}.state").read_bytes())

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_rollback_removes_transition_rewrite_and_its_target(self):
        self.curiosity_world()
        query = "Imagine: Predict cost for weaver | weft warp weft"
        with self.store.session():
            self.dialogue("Study transitions for loom", "Study transitions for dryer", "Checkpoint Pi")
            r = self.dialogue("Study transitions for furnace", "Transition grammar", "Study transitions for weaver")
            self.assertIn("Reproduced furnace", r)
            self.assertIn("Estimated cost 27 minutes.", self.dialogue(query))
            self.dialogue("Rollback Pi")
            r = self.dialogue("Transition grammar", query)
            self.assertIn("No active transition rewrite", r)
            self.assertIn("need a verified", r)
            for name in ("furnace", "weaver"):
                self.assertFalse((self.profile/f"cost_{name}.state").exists())
            self.assertIn("Reproduced furnace", self.dialogue("Study transitions for furnace", "Transition grammar"))

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_measurement_operator_checkpoint_restores_parent_and_pending_checks(self):
        self.curiosity_world()
        pending = self.profile/"cost_press.state"
        operator = self.profile/"cost_loom.state"
        query = "Schedule jobs press | print fold cut print"
        with self.store.session():
            self.dialogue("Study costs for loom", "Study transitions for press", "Checkpoint Pi")
            before = [p.read_bytes() for p in (operator, pending)]
            self.assertIn("two fresh challenges", self.dialogue("Research costs"))
            self.assertIn("Estimated 15 minutes", self.dialogue(query))
            self.dialogue("Rollback Pi")
            self.assertEqual(before, [p.read_bytes() for p in (operator, pending)])
            self.assertIn("first", self.dialogue(query))
            self.assertIn("Reusing the measurement operator from loom", self.dialogue("Research costs"))
            self.assertIn("Estimated 15 minutes", self.dialogue(query))

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_meter_research_resumes_stalled_problems_before_sleep_and_rolls_back(self):
        self.curiosity_world()
        pump = self.profile/"cost_pump.state"
        lift = self.profile/"cost_cargo-lift.state"
        question = "Imagine: Predict cost for pump | halt coast run halt run"
        with self.store.session():
            self.assertIn("No supported cost program",self.dialogue("Study costs for pump"))
            goal = "Please raise the platform | minimize joules | 2 steps"
            self.assertIn("17 joules.",self.dialogue(goal,"Curiosity off","Checkpoint Pi"))
            originals = [file.read_bytes() for file in (pump,lift)]
            self.assertNotIn("Cost research",self.dialogue("Sleep"))
            self.assertEqual(originals,[file.read_bytes() for file in (pump,lift)])
            r = self.dialogue("Curiosity on","Sleep")
            self.assertIn("Cost research on pump.",r)
            self.assertIn("Trying verified programs from cargo-lift",r)
            self.assertIn("Estimated cost 229 tokens.",self.dialogue(question))
            self.assertEqual(originals[1],lift.read_bytes())
            self.assertNotEqual(originals[0],pump.read_bytes())
            self.dialogue("Rollback Pi")
            self.assertEqual(originals,[file.read_bytes() for file in (pump,lift)])
            self.assertIn("need a verified",self.dialogue(question))
            self.assertIn("plan prime lift",self.dialogue("Continue plan"))
            self.assertIn("17 joules.",self.dialogue("Imagine: "+goal))

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_action_cost_search_resumes_and_rolls_back_with_both_sources(self):
        link_or_copy(ROOT/"tools",self.root/"tools")
        native = self.root/"examples/native"
        (native/"benches").mkdir(parents=True)
        (native/"measurements").mkdir()
        shutil.copy2(ROOT/"examples/native/measurements/wattmeter.pair",native/"measurements")
        # Equal prices put the only successful three-step trace last.
        (native/"benches/line.bench").write_text(
            "reset a\na 0 red a blue a green b\nb 0 red a blue a green c\n"
            "c 0 red a blue a green d\nd 1 red a blue a green d\n")
        query = ("Plan goal 1 for line | minimize joules | 3 steps"
                 " | red=2 amps for 2 ticks | blue=2 amps for 2 ticks | green=2 amps for 2 ticks")
        probes = self.profile/"probes_line.txt"
        journal = self.profile/"demonstrations.txt"
        with self.store.session():
            first = self.dialogue("Use meter to estimate joules",query,"Checkpoint Pi")
            self.assertIn("32 new readings",first)
            self.assertNotIn("Minimum estimated",first)
            partial = probes.read_bytes()
            before = journal.read_bytes()
            self.assertNotIn(b"1 green green green",partial)
            r = self.dialogue("Continue plan","Why?")
            self.assertIn("plan green green green",r)
            self.assertIn("8 + 8 + 8 = 24 joules.",r)
            self.assertIn("40 outcomes, including 8 new readings",r)
            self.assertIn(b"1 green green green",probes.read_bytes())
            self.assertEqual(before,journal.read_bytes())
            self.dialogue("Example: meter 2 amps for 3 ticks => 999")
            self.assertIn("need a verified cost rule",self.dialogue("Continue plan"))
            self.dialogue("Rollback Pi")
            self.assertEqual(partial,probes.read_bytes())
            self.assertEqual(before,journal.read_bytes())
            self.assertIn("need a recorded outcome",self.dialogue("Imagine: "+query))
            self.assertEqual(partial,probes.read_bytes())
            self.assertIn("plan green green green",self.dialogue("Continue plan"))
            self.assertIn("Plan cleared",self.dialogue("Cancel plan"))
            self.assertIn("no pending planning observation",self.dialogue("Continue plan"))

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_future_resumes_from_real_observations_and_rolls_back(self):
        link_or_copy(ROOT/"tools",self.root/"tools")
        lessons = [f"Example: grow {a} buds with {b} drops => {(a+b)*b}"
                   for a,b in [(2,3),(3,4),(4,2),(5,3),(6,4),(7,2)]]
        query = "Compare futures: grow 3 buds with 1 to 4 drops | 2 steps | budget 5 | maximize"
        first = "Example: grow 3 buds with 3 drops => 18"
        second = "Example: grow 18 buds with 2 drops => 40"
        journal = self.profile/"demonstrations.txt"
        with self.store.session():
            r = self.dialogue(*lessons,query,"Why?","Checkpoint Pi")
            self.assertIn("Spend 4 first. Next 28. Final 29.",r)
            self.assertIn("Inputs [3, 2] give states [3, 18, 40]. Total spent 5.",r)
            before = journal.read_bytes()
            self.assertEqual(before.count(b"answer|grow "),6)
            other = self.dialogue("Example: grow 3 buds with 1 drops => 4")
            self.assertNotIn("simulated branch",other)
            r = self.dialogue(first,"Why?")
            self.assertIn("That matched a simulated branch.",r)
            self.assertIn("Simulated 1 step with budget 2.",r)
            self.assertIn("Best first step: grow 18 buds with 2 drops.",r)
            self.assertIn("Inputs [2] give states [18, 40].",r)
            self.assertIn("The forecast is complete.",self.dialogue(second))
            self.assertEqual(journal.read_bytes().count(b"answer|grow "),9)
            self.dialogue("Rollback Pi")
            self.assertEqual(journal.read_bytes(),before)
            self.assertIn("Simulated 1 step with budget 2.",self.dialogue(first))
            self.assertIn("Forecast cleared.",self.dialogue("Cancel forecast"))
            self.assertNotIn("simulated branch",self.dialogue(second))
            self.assertEqual(journal.read_bytes().count(b"answer|grow "),8)

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_curiosity_prioritizes_a_split_then_a_quantity_and_rolls_back(self):
        tables = self.curiosity_world()
        (tables/"aaa.pair").write_text("scan @a books with @b boxes\n1 2 2\n2 3 6\n3 4 12\n4 5 20\n5 6 30\n")
        (tables/"zzz.pair").write_text("mix @a bags with @b bins\n0 0 0\n1 2 6\n8 8 128\n")
        lessons = [f"Example: mix {i} bags with {i} bins => {2*i*i}" for i in range(1,7)]
        journal = self.profile/"demonstrations.txt"
        with self.store.session():
            r = self.dialogue("Curiosity off",*lessons,"Use pack to estimate parcels","Checkpoint Pi")
            self.assertNotIn("Measured",r)
            before = journal.read_bytes()
            first = self.dialogue("Curiosity on","Sleep")
            self.assertEqual(first.count("Measured pair/"),1)
            self.assertIn("Measured pair/zzz at 1 2: 6.",first)
            state = native_value((self.profile/"pi_mind.state").read_text())["state"]
            self.assertIn("chat:mix @a bags with @b bins",state["episodes"])
            self.assertIn("Simulated prediction: 52.",self.dialogue("Imagine: mix 9 bags with 4 bins"))
            second = self.dialogue("Live a day")
            self.assertIn("Measured pair/packing",second)
            self.assertNotIn("Measured pair/aaa",second)
            self.assertNotIn("Measured pair/zzz",second)
            self.assertIn("(verified)",self.dialogue("Learned quantities"))
            restored = self.dialogue("Rollback Pi","Curiosity status","Cognition status")
            self.assertIn("Curiosity off",restored)
            self.assertIn("Verified demonstration programs: 0",restored)
            self.assertEqual(journal.read_bytes(),before)
            self.assertFalse((self.profile/"pi_mind.state").exists())
            self.assertNotIn("Measured",self.dialogue("Sleep"))
            self.assertEqual(journal.read_bytes(),before)

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_curiosity_challenges_a_saved_rule_and_withdraws_its_descendant(self):
        import sequence_lessons as seq
        tables = self.curiosity_world()
        # This trial isolates a challenge to a verified rule. Unexplored
        # instruments have higher priority, so start with no bundled pairs.
        for table in tables.glob("*.pair"):
            table.unlink()
        with self.store.session():
            self.assertIn("16907",self.dialogue(*seq.lesson()))
            (tables/"scale.pair").write_text("weigh @a beams with @b struts\n5 4 999\n")
            r = self.dialogue("Sleep")
            self.assertIn("Measured pair/scale at 5 4: 999.",r)
            self.assertIn("ruled out every prediction [126]",r)
            self.assertIn("need a verified",self.dialogue("Imagine: invoice 5 beams with 4 struts"))
            memory = native_value((self.profile/"pi_mind.state").read_text())["state"]["episodes"]
            self.assertNotIn("chat:weigh @a beams with @b struts",memory)
            self.assertNotIn("chat:invoice @a beams with @b struts",memory)
            self.assertIn("chat:rate @a grams with @b struts",memory)
            self.assertNotIn("Measured",self.dialogue("Sleep"))

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_host_mind_requests_finish_in_order_on_one_schedule(self):
        self.install_launcher()
        test_compiler(self.root / "out")
        (self.profile / "pi.genome").write_text(
            "days 2\nattempts 1\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        reply = self.launch(turns=[
            "Curiosity off", "Sleep", "Live a day",
            "Run program mind | .pi-profile/pi_vocab.txt | half | nodream",
            "Checkpoint Pi",
        ], timeout=180)
        self.assertLess(reply.index("Job 1 (mind) done."), reply.index("Started job 2 (mind)"))
        self.assertLess(reply.index("Job 2 (mind) done."), reply.index("day 5 ("))
        self.assertIn("Pi checkpoint saved.", reply)
        # Two days, one day, then two more. All three requests completed
        # before the bookmark and the next available day is six.
        folder, _ = self.store.verify(self.store.read("ANCHOR"))
        state = native_value((folder / "files" / "pi_mind.state").read_text())
        self.assertEqual(state["day"], 6)
        self.assertEqual(state["end"], 5)

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_managed_sleep_job_is_joined_and_resumes_on_the_next_day(self):
        for name in ["tools", "src", "examples"]:
            link_or_copy(ROOT / name, self.root / name)
        test_compiler(self.root / "out")
        (self.profile / "pi.genome").write_text("days 1\nattempts 1\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        with self.store.session():
            first = subprocess.run([CHAT], cwd=self.root, input="Sleep\nCheckpoint Pi\n", text=True, capture_output=True, timeout=120)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertIn("available after it finishes", first.stdout)
            self.assertIn("Measured pair/packing",first.stdout)
            self.assertIn("Simulated prediction: 126.",self.dialogue("Imagine: pack 11 crates with 7 extras"))
            self.assertIn("done", first.stdout)
            state = native_value((self.profile / "pi_mind.state").read_text())
            self.assertEqual(state["day"], 2)
            anchor = self.store.commit(anchor=True)
            second = subprocess.run([CHAT], cwd=self.root, input="The sum of nells for 2 and 3 is 10.\n24.\nSleep\n", text=True, capture_output=True, timeout=120)
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            state = native_value((self.profile / "pi_mind.state").read_text())
            self.assertEqual(state["day"], 3)
            self.assertTrue(state["state"]["lib"])
            # Both jobs ran, but the second reused the first job's executable.
            compiles = (self.profile / "pi_compiles.txt").read_text()
            self.assertEqual(compiles.count("=== ok\n---\nmind\n"), 1)
            self.assertFalse(any(name.startswith("pic-job-") for name in self.store.inventory()[0]))
            self.store.restore(anchor)
            state = native_value((self.profile / "pi_mind.state").read_text())
            self.assertEqual(state["day"], 2)

    @unittest.skipUnless(CHAT, "native chat not supplied")
    def test_managed_softwell_runner_joins_the_same_profile_checkpoint(self):
        for name in ["tools", "src", "examples"]:
            link_or_copy(ROOT / name, self.root / name)
        test_compiler(self.root / "out")
        (self.profile / "pi.genome").write_text("days 1\nattempts 1\ncap 40\nshards 1\ndreams 0\nnightwords 0\n")
        with self.store.session():
            first = subprocess.run([CHAT], cwd=self.root, input="run program mindsvc\nCheckpoint Pi\n", text=True, capture_output=True, timeout=120)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertNotIn("Program exited", first.stdout)
            image = self.profile / "pi_softwell.swssd"
            self.assertTrue(image.exists())
            pointer = self.store.read("ANCHOR")
            _, manifest = self.store.verify(pointer)
            self.assertIn(image.name, manifest["files"])



if __name__ == "__main__":
    unittest.main(verbosity=2)
