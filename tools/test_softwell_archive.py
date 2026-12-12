"""Incremental managed profile generations for native Softwell images."""
import hashlib
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from profile_checkpoint import CheckpointError, ProfileStore


def image(*records, logical=1 << 30):
    header = struct.pack("<8sQQ", b"SWPG0001", logical, len(records))
    pages = b"".join(struct.pack("<Q", index) + bytes([fill]) * 4096
                     for index, fill in records)
    return header + pages + hashlib.sha256(header + pages).digest()


class Archive(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.store = ProfileStore(self.root)
        self.store.profile.mkdir()
        self.path = self.store.profile / "pi_softwell.swssd"
        self.note = self.store.profile / "note"

    def pack(self, pointer):
        return self.store.control / "generations" / pointer["generation"] / "softwell.pages"

    def test_changed_pages_only_and_restore_across_restart(self):
        first = image((0, 1), (131403, 2), (262143, 3))
        self.path.write_bytes(first)
        when = self.path.stat()
        anchor = self.store.commit(anchor=True)
        self.assertEqual(self.pack(anchor).stat().st_size, 3 * 4096)
        second = image((0, 1), (131403, 4), (262143, 3))
        self.path.write_bytes(second)
        os.utime(self.path, ns=(when.st_atime_ns, when.st_mtime_ns))
        changed = self.store.commit()
        self.assertEqual(self.pack(changed).stat().st_size, 4096)
        self.assertEqual(self.store.commit(), changed)
        self.note.write_bytes(b"hello")
        latest = self.store.commit()
        self.assertFalse(self.pack(latest).exists())
        self.store = ProfileStore(self.root)
        self.store.restore(self.store.read("ANCHOR"))
        self.assertEqual(self.path.read_bytes(), first)
        self.assertFalse(self.note.exists())
        self.store.restore(latest)
        self.assertEqual(self.path.read_bytes(), second)
        self.assertEqual(self.note.read_bytes(), b"hello")

    def test_deduplication_reindexing_and_disappearance(self):
        self.path.write_bytes(image((0, 44), (22, 44), (33, 14)))
        initial = self.store.commit()
        self.assertEqual(self.pack(initial).stat().st_size, 2 * 4096)
        shifted = image((18, 14), (55, 44))
        self.path.write_bytes(shifted)
        later = self.store.commit()
        self.assertFalse(self.pack(later).exists())
        self.path.unlink()
        empty = self.store.commit()
        self.store.restore(later)
        self.assertEqual(self.path.read_bytes(), shifted)
        self.store.restore(empty)
        self.assertFalse(self.path.exists())

    def test_reject_short_reads_corrupt_pages_and_missing_ancestors(self):
        self.path.write_bytes(image((0, 1)))
        original = self.store.commit()
        self.path.write_bytes(image((0, 1), (1, 2)))
        later = self.store.commit()
        self.note.write_bytes(b"keep this")
        for replacement in (bytes(4096), bytes(4095), None):
            if replacement is None:
                self.pack(original).unlink()
            else:
                self.pack(original).write_bytes(replacement)
            with self.assertRaises(CheckpointError):
                self.store.restore(later)
            self.assertEqual(self.note.read_bytes(), b"keep this")
            self.assertFalse(self.store.read("RESTORE"))

    def test_malformed_image_cannot_advance_head(self):
        initial = self.store.commit(anchor=True)
        valid = image((1, 3))
        for data in (valid[:4], valid[:9], valid[:-1], valid + b"x", valid[:-32] + bytes(32),
                     valid.replace(b"SWPG0001", b"SWPG0002"), image(),
                     image((2, 3), (2, 4)), image((2, 3), (1, 4)),
                     image((3, 4), logical=4096), image((0, 1), logical=4097),
                     image((1, 1), logical=(1 << 30) + 4096)):
            self.path.write_bytes(data)
            with self.assertRaises(CheckpointError):
                self.store.commit()
            self.assertEqual(self.store.read("HEAD"), initial)
            self.assertEqual(self.store.read("ANCHOR"), initial)

    def test_legacy_images_and_failed_publication(self):
        self.path.write_bytes(b"original dense bytes")
        legacy = self.store.commit()
        self.assertEqual(self.store.verify(legacy)[1]["version"], 1)
        self.path.write_bytes(image((1, 4)))
        with patch.object(self.store, "write", side_effect=OSError("cannot publish")):
            with self.assertRaises(OSError):
                self.store.commit()
        self.assertFalse(list(self.store.control.rglob("softwell.pages")))
        self.assertEqual(self.store.read("HEAD"), legacy)
        new = self.store.commit()
        self.store.restore(legacy)
        self.assertEqual(self.path.read_bytes(), b"original dense bytes")
        self.store.restore(new)
        self.assertEqual(self.path.read_bytes(), image((1, 4)))

    def test_rebase_bounds_pack_reads(self):
        with patch("profile_checkpoint.MAX_PACKS", 2):
            for count in range(1, 4):
                data = image(*[(i, i + 1) for i in range(count)])
                self.path.write_bytes(data)
                head = self.store.commit()
            self.assertEqual(self.pack(head).stat().st_size, 3 * 4096)
            self.path.unlink()
            self.store.restore(head)
            self.assertEqual(self.path.read_bytes(), data)


if __name__ == "__main__":
    unittest.main()
