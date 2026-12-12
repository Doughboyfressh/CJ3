"""Exercise real vSSD saves, compatibility and coordinated recovery."""
import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from profile_checkpoint import ProfileStore


CHECK = Path(sys.argv.pop(1)).resolve()


def unpack(blob):
    magic, size, count = struct.unpack_from("<8sQQ", blob)
    if (magic != b"SWPG0001" or len(blob) != 56 + 4104 * count
            or hashlib.sha256(blob[:-32]).digest() != blob[-32:]):
        raise ValueError("bad compact image")
    records = list(struct.iter_unpack("<Q4096s", blob[24:-32]))
    return size, records


class Images(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.first, self.changed, self.cleared = (self.root / s for s in ("first", "changed", "cleared"))
        self.logical = int(self.run_check("make", self.first, self.changed, self.cleared))
        self.original = self.first.read_bytes()

    def run_check(self, *args):
        return subprocess.check_output([CHECK, *args], cwd=self.root, timeout=60, text=True).strip()

    def test_dirty_zero_and_incremental_restore(self):
        self.assertEqual(self.original, self.cleared.read_bytes())
        size, pages = unpack(self.original)
        self.assertEqual(size, self.logical)
        self.assertEqual(size, 131411 * 4096)
        self.assertLess(len(self.original), 32768)
        self.assertTrue(all(any(block) for _, block in pages))
        more = dict(unpack(self.changed.read_bytes())[1])
        self.assertEqual(more.pop(2), struct.pack("<d", 42.5).ljust(4096, b"\0"))
        self.assertEqual(dict(pages), more)
        store = ProfileStore(self.root)
        store.profile.mkdir()
        image = store.profile / "pi_softwell.swssd"
        image.write_bytes(self.original)
        anchor = store.commit(anchor=True)
        image.write_bytes(self.changed.read_bytes())
        path, _ = store.verify(store.commit())
        self.assertEqual((path / "softwell.pages").stat().st_size, 4096)
        store.restore(anchor)
        self.assertEqual(image.read_bytes(), self.original)
        self.assertEqual(int(self.run_check("read", image)), size)

    def test_legacy_flat_image_migrates_losslessly(self):
        size, pages = unpack(self.original)
        flat = self.root / "legacy"
        with flat.open("wb") as f:
            f.truncate(size)
            for index, data in pages:
                f.seek(index * 4096)
                f.write(data)
        migrated = self.root / "new"
        self.assertEqual(int(self.run_check("read", flat, migrated)), size)
        self.assertEqual(migrated.read_bytes(), self.original)

    def test_corruption_and_invalid_directories_are_refused(self):
        raw = self.original
        bad = [raw[:-1], raw + b"x", b"X" + raw[1:], raw[:90] + b"x" + raw[91:]]
        for offset, value in [(8, 2**30 + 4096), (16, 4097), (24, self.logical // 4096),
                              (24 + 4104, 131403), (32, 0)]:
            data = bytearray(raw[:-32])
            struct.pack_into("<Q", data, offset, value)
            bad.append(data + hashlib.sha256(data).digest())
        for i, damaged in enumerate(bad):
            with self.subTest(corruption=i):
                self.first.write_bytes(damaged)
                self.assertEqual(self.run_check("read", self.first, self.changed), "failed")
                self.assertEqual(self.first.read_bytes(), damaged)


if __name__ == "__main__":
    unittest.main()
