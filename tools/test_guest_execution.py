"""Exercise the private Softwell runner and optionally compile guest images."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CHECK = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None
COMPILER = None
if CHECK and len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
    COMPILER = Path(sys.argv.pop(1)).resolve()
BASE = 4096


def word(op, dst=0, a=0, b=0, imm=0):
    """Encode an instruction independently of the Pi helpers."""
    return op + (dst << 8) + (a << 16) + (b << 24) + (imm << 32)


def run(words, inputs=(), entry=0, budget=64, extra=0):
    return ["registers", words, inputs, entry, budget, extra]


@unittest.skipUnless(COMPILER, "supply the compiler after guestcheck")
class GuestCompilation(unittest.TestCase):
    def test_softwell_images_match_golden(self):
        native = Path(__file__).resolve().parents[1] / "examples" / "native"
        # The two installable packages are linked at Softwell system slot 0.
        # The remaining standalone kernels use the compiler's default base.
        slot_zero = str(0x10009000)
        cases = [
            ("pkgtest", "swpkg-pkgtest.sw", [slot_zero]),
            ("pkgtest2", "swpkg-pkgtest2.sw", [slot_zero]),
            ("swops", "swops-compiled.sw", []),
            ("swmatvec", "swmatvec-compiled.sw", []),
            ("swlayer0", "swlayer0-compiled.sw", []),
        ]
        with tempfile.TemporaryDirectory() as root:
            for name, golden, args in cases:
                with self.subTest(source=name):
                    source = native / (name + ".pi")
                    self.assertEqual(source.read_bytes().splitlines()[0], b"# target softwell")
                    image = Path(root) / (name + ".sw")
                    subprocess.check_output([COMPILER, source, image, "softwell", *args],
                                            cwd=root, timeout=60)
                    self.assertEqual(image.read_bytes(), (native / "golden" / golden).read_bytes())


@unittest.skipUnless(CHECK, "supply the native guestcheck executable")
class GuestExecution(unittest.TestCase):
    def check_batch(self, cases):
        # A single process checks both diagnostic registers and the global
        # RAM pointer after every call, including rejections and faults.
        data = "".join(json.dumps(q) + "\n" for q, _ in cases)
        with tempfile.TemporaryDirectory() as root:
            out = subprocess.check_output([CHECK], cwd=root, input=data, text=True, timeout=30)
            self.assertEqual(list(Path(root).iterdir()), [])
        replies = out.splitlines()
        self.assertEqual(len(replies), len(cases))
        for (request, expected), reply in zip(cases, replies):
            with self.subTest(request=request):
                self.assertEqual(json.loads(reply), expected)

    def test_private_registers_and_stop_causes(self):
        halt = word(12, a=31)
        write = word(2, 31, imm=-17)
        self.check_batch([
            (run([halt], list(range(1, 32)), budget=1), [31, 0]),
            (run([halt], budget=1, extra=31), [0, 0, 0]),
            (run([write, halt], budget=2), [-17, 1]),
            (run([write, halt], budget=1), None),  # HALT needs its own fetch
            (run([halt], budget=1), [0, 0]),
            (run([write], budget=2), None),  # fell past the code partition
            (run([word(8, imm=BASE)]), None),  # infinite branch, preempted
            (run([word(1, 32), halt]), None),  # illegal register
            (["fault"], [None, 3, 1]),  # memory fault after one retirement
            (run([halt], budget=1), [0, 0]),
            (run([write] * 63 + [halt]), [-17, 63]),
        ])

    def test_entry_branch_and_extra_register(self):
        # Start after an earlier HALT. The fused comparison and branch
        # still retire separately, whether or not the jump is taken.
        words = [word(12), word(21, 3, 1, 2), word(20, a=3, imm=BASE + 32),
                 word(6, 4, 1, 2), word(12, a=4)]
        self.check_batch([
            (run(words, [2, 3], 1, 3, 3), [0, 2, 1]),
            (run(words, [3, 2], 1, 4, 3), [1, 3, 0]),
            (run(words, [3, 2], 1, 3, 3), None),
            (run(words, [2, 3], 1, 2, 3), None),
            (run(words, [2, 3], 1, 1, 3), None),
        ])

    def test_loader_rejects_bad_shapes_and_nonlocal_programs(self):
        halt = word(12)
        invalid = [run([]), run([halt] * 65), run([halt], [0] * 32),
                   run(None), run([None]), run([halt], {}), run([halt], ["1"])]
        invalid += [run([halt], entry=x) for x in (-1, 1, "0")]
        invalid += [run([halt], budget=x) for x in (0, 65, None)]
        invalid += [run([halt], extra=x) for x in (-1, 32, [])]
        # Even unreachable words must pass the opcode and target filters.
        invalid += [run([halt, word(op)]) for op in (0, 3, 4, 10, 11, 18, 19, 23, 32, 33, 48, 49, 50, 51, 255)]
        invalid += [run([halt, word(op, imm=target)]) for op in (8, 9, 20)
                    for target in (BASE - 8, BASE + 1, BASE + 16)]
        self.check_batch([(q, None) for q in invalid])

    def test_callers_share_executor_without_carrying_state(self):
        frame = dict(event="ok", target=1, x=0, sound=0, balance=50, reach=1,
                     contact=1, grip=1, raised=1, fresh=1)
        tree = [3, 4, 5, -1, 0, 1, 2]
        same = dict(rows=[[4], [4]], targets=[0, 1], budget=1)
        different = dict(rows=[[4], [7]], targets=[1, 1], budget=1)
        # Reuse one probe pool across a late timeout, unrelated policies
        # and different data of the same shape. Both kernels must agree.
        self.check_batch([
            (["probe", same, 29, 1], [[[3], [3]], [1, 2], 28]),
            (["motor", frame, 3], ["stop", 2]),
            (["motor", frame, 2], None),
            (["probe", same, 28, 1], None),
            (["sense", tree, 0, 0, 8], [-1, 7]),
            (["sense", tree, 0, 0, 7], None),
            (["station", 5, 2, 4], {"target": 9, "steps": 10}),
            (["station", 1, 1, 2], {"target": 0, "steps": 10}),
            (["trust", 1, 1, 6, 5], {"clue": 0, "steps": 4}),
            (["work", 2, 5, 6, 8, 1], {"choice": 2, "probe": 4, "steps": 19}),
            (["probe", different, 29, 1], [[[1], [2]], [3, 3], 28]),
            (["probe", different, 51, 0], [[[1], [2]], [3, 3], 50]),
            (["probe", same, 29, 1], [[[3], [3]], [1, 2], 28]),
        ])


if __name__ == "__main__":
    unittest.main()
