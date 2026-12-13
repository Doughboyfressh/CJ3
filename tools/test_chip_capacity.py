"""Compare chat's native Softwell capacities with real allocator boundaries."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
COMPILER = CHAT = None
if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("usage: test_chip_capacity.py COMPILER CHAT")
    COMPILER, CHAT = (Path(arg).resolve() for arg in sys.argv[1:3])
    del sys.argv[1:3]


DRIVER = """\
skill main() -> Any {
  let chip = rt_softwell()
  do print(str(chip))
  do print(str(rt_gpu_meminfo()))
  let first = rt_gpu_alloc(65537)
  do print(str(rt_gpu_meminfo()))
  let second = rt_gpu_alloc(chip[0]-65537)
  do print(str([first > 0, second-first, rt_gpu_alloc(1)]))
  do print(str(rt_gpu_meminfo()))
  do rt_sw_rewind()
  do print(str(rt_gpu_meminfo()))
  let base = rt_sw_prog()
  do rt_sw_page(base,9)
  do print(str(rt_gpu_meminfo()))

  let page = chip[2]
  let one = rt_sw_ssd_alloc(1)
  let two = rt_sw_ssd_alloc(page+1)
  let floor = rt_sw_ssd_floor(1)
  do print(str([one,two,floor]))
  do rt_sw_ssd_floor(5)
  let tail = rt_sw_ssd_alloc(chip[1]-5*page)
  do print(str([tail,rt_sw_ssd_alloc(1)]))

  # Round-trip the final double in both devices. Bit 31 reverses DMA.
  let ram_last = chip[0]-8
  let ssd_last = chip[1]-8
  do rt_sw_ssd_put(ssd_last,0,42.5)
  let read = rt_sw_dma(ram_last,ssd_last,8)
  let write = rt_sw_dma(ram_last,0,2147483648+8)
  do print(str([read,write,rt_sw_ssd_real(0,0),rt_sw_dma(ram_last,0,9),rt_sw_dma(0,ssd_last,9)]))
  do exit(0)
}
"""


@unittest.skipUnless(COMPILER and CHAT, "supply compiler and chat binaries")
class ChipCapacity(unittest.TestCase):
    def test_capacity_usage_and_resume_floor(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "out").mkdir()
            source = root / "capacity.pi"
            source.write_text(DRIVER, encoding="utf-8")
            exe = root / ("capacity" + COMPILER.suffix)
            subprocess.check_output([COMPILER, source, exe], cwd=ROOT, timeout=60)
            result = subprocess.check_output([exe], cwd=root, text=True, timeout=30)
            reply = subprocess.check_output([CHAT, "ask", "Check the chip"], cwd=root,
                                            text=True, timeout=30)

        chip, empty, used, alloc, full, reset, paged, slots, tail, dma = map(json.loads, result.splitlines())
        ram, ssd, page, bus, sms = chip
        self.assertEqual(chip, [512 << 20, 1 << 30, 4096, 32, 256])
        self.assertEqual(reply.split(". clock ")[0],
                         f"chip: RAM {ram} bytes, SSD {ssd} bytes, page {page} bytes, bus {bus} bytes, SMs {sms}")
        self.assertEqual(empty, [ram, ram])
        self.assertEqual(used, [ram - 65537, ram])
        self.assertEqual(alloc, [1, 65537, -700])
        self.assertEqual(full, [0, ram])
        self.assertEqual(reset, empty)
        self.assertEqual(paged, [ram - 16, ram])  # 9 program bytes, aligned to 8
        # Page reservations cannot move the cursor backwards. An allocation
        # after a five-page reservation starts at that byte offset.
        self.assertEqual(slots, [0, page, 3])
        self.assertEqual(tail, [5 * page, -800])
        self.assertEqual(dma, [0, 0, 42.5, -1, -1])


if __name__ == "__main__":
    unittest.main()
