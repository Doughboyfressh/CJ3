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


def window(words, inputs=(), entry=0, budget=64, first=1, width=0):
    return ["window", words, inputs, entry, budget, first, width]


@unittest.skipUnless(COMPILER, "supply the compiler after guestcheck")
class GuestCompilation(unittest.TestCase):
    def test_fixed_programs_survive_release_and_recheck_each_input(self):
        # Run more distinct builders than the code store can hold. Count
        # actual assembler calls to distinguish a hit from a fresh build.
        root = Path(__file__).resolve().parents[1]
        (root / "out").mkdir(exist_ok=True)
        source = r'''
import "../../src/pi/swguest.pi"
import "../../src/pi/json.pi"

# A global skill takes precedence over a local callable of the same name.
# This decoy must never replace the assembler supplied to the loader.
skill build() -> Any { return [] }

# Use a file only in this diagnostic, to count assembly across releases.
skill ratio() -> Any {
  do write_file("calls",read_file("calls") ++ "x")
  return [sw_word(sw_op_div(),3,1,2,0),sw_word(sw_op_halt(),0,3,0,0)]
}

skill invalid() -> Any {
  return [sw_word(sw_op_halt(),0,0,0,0),sw_word(sw_op_load(),3,0,0,0)]
}

skill main() -> Any {
  do write_file("calls","")
  let baseline = rt_memused()
  for n in range(0,2) {
    let m = mark()
    let captured = fn() => [sw_word(sw_op_li(),1,0,0,n),sw_word(sw_op_halt(),0,1,0,0)]
    do print(json_text([
      rt_sw_window(invalid,[],0,2,1,0),
      rt_sw_window(captured,[],0,2,1,0),
      rt_sw_window(ratio,[27,3+n],0,2,3,1),
      rt_sw_registers(ratio,[27,3],0,2,3),
      rt_sw_window(ratio,[27,0],0,2,3,1),
      rt_sw_window(ratio,[27,-1],0,2,3,1),
      rt_sw_window(ratio,[27],0,2,3,1),
      rt_sw_window(ratio,[27,3],0,1,3,1),
      rt_sw_window(ratio,[27,3],1,1,3,1)]))
    for build in [BUILDERS] {
      let result = rt_sw_registers(build,[],0,2,0)
      do print(json_text(result))
    }
    do release(m,null)
    if rt_memused() != baseline { do fail("leaked request memory") }
  }
  do exit(0)
}
'''
        builders = [f'fn() => [sw_word(sw_op_li(),1,0,0,{i}),sw_word(sw_op_halt(),0,1,0,0)]'
                    for i in range(20)]
        with tempfile.TemporaryDirectory(dir=root / "out") as folder:
            path = Path(folder)
            program = path / "fixed.pi"
            binary = path / ("fixed" + COMPILER.suffix)
            program.write_bytes(source.replace("BUILDERS", ",".join(builders)).encode())
            subprocess.check_output([COMPILER, program, binary], cwd=root, timeout=120)
            lines = subprocess.check_output([binary], cwd=folder, timeout=30).splitlines()
            self.assertEqual((path / "calls").read_text(), "x")
        expected = []
        for answer in (9, 6):
            expected.append([None, None, [answer, 1, answer], None, None, None, None, None, [0, 0, 0]])
            expected.extend([i, 1] for i in range(20))
        self.assertEqual(list(map(json.loads, lines)), expected)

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

    def test_language_reservations_and_cargo_use_the_same_guest_limits(self):
        cases = []
        for n in range(14):
            words = ["continue"] * n
            cases.append((["delivery", words, 64], [n, n+2] if 1 <= n <= 12 else None))
            if n:
                cases.append((["delivery", words, n+2], None))
                for i in range(n):
                    corrupt = list(words)
                    corrupt[i] = "wait"
                    cases.append((["delivery", corrupt, 64], None))
            for slots in range(49):
                expected = [1, 10, slots-n, 0] if 1 <= n <= min(12, slots) else None
                cases.append((["contract", slots, n, 0, 0, 0, 11], expected))
        for load in range(1, 7):
            for lifted in (0, 1):
                args = ["contract", 1, 1, 282, load, lifted]
                cases.append((args + [11], [1, 10, 0, 282+load*lifted]))
                cases.append((args + [10], None))
        cases.append((["contract", 1, 1, 288, 6, 1, 64], None))
        self.check_batch(cases)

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
            (run([word(1, 0, 1), word(12)], [77], budget=2), [0, 1]),
            (window([word(1, 0, 1), word(5, 2, 1, 0), word(12, a=2)], [77]), [77, 2]),
            (["fault"], [None, 3, 1]),  # memory fault after one retirement
            (run([halt], budget=1), [0, 0]),
            (run([write] * 63 + [halt]), [-17, 63]),
        ])

    def test_assembler_checks_each_field_before_packing(self):
        cases = [(["encode", op, d, a, b, n], word(op, d, a, b, n))
                 for op, d, a, b in ((2, 1, 0, 0), (5, 31, 30, 29), (255, 31, 31, 31))
                 for n in (-(1 << 30), -17, 0, 1, BASE, (1 << 30)-1)]
        for index, limit in enumerate((256, 32, 32, 32, 1 << 30)):
            for bad in (None, "1", limit, -(1 << 30)-1 if index == 4 else -1):
                fields = [2, 4, 2, 1, 0]
                fields[index] = bad
                cases.append((["encode", *fields], None))
        self.check_batch(cases)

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

    def test_register_window_returns_one_complete_transition(self):
        # The comparison and jump retire separately. If the jump skips
        # the subtraction the untouched register must still be zero.
        words = [word(12), word(21, 3, 1, 2), word(20, a=3, imm=BASE + 32),
                 word(6, 4, 1, 2), word(12, a=4)]
        full = list(range(1, 32))
        self.check_batch([
            (window(words, [9, 4], 1, 4, 1, 4), [5, 3, 9, 4, 0, 5]),
            (window(words, [9, 4], 1, 3, 1, 4), None),
            (window(words, [4, 9], 1, 3, 3, 2), [0, 2, 1, 0]),
            (window(words, [4, 9], 1, 2, 3, 2), None),
            (window([word(12, a=31)], full, width=31), [31, 0, *full]),
            (window([word(12, a=31)], first=31, width=1), [0, 0, 0]),
            (window([word(12, a=31)], full), [31, 0]),
        ])

    def test_divisors_must_be_immutable_positive_inputs(self):
        halt = word(12, a=3)
        arithmetic = [word(18, 3, 1, 2), word(19, 4, 1, 2), halt]
        cases = [(window(arithmetic, [x, y], first=3, width=2), [x // y, 2, x // y, x % y])
                 for x in (-27, -1, 0, 1, 27) for y in (1, 3, 8)]
        for op in (18, 19):
            div = word(op, 3, 1, 2)
            write = word(2, 2, imm=1)
            cases.extend([
                (run([div, halt], [7, 3]), None),  # policy interface stays narrow
                (window([div, halt], [7]), None),
                (window([div, halt], [7, 0]), None),
                (window([div, halt], [7, -1]), None),
                (window([write, div, halt], [7, 3]), None),
                (window([div, halt, write], [7, 3]), None),
                (window([word(op, 2, 1, 2), halt], [7, 3]), None),
                (window([word(op, 3, 1, 0), halt], [7, 3]), None),
                (window([word(op, 3, 1, 31), halt], [7] + [0]*29 + [3]), [7 // 3 if op == 18 else 7 % 3, 1]),
            ])
        self.check_batch(cases)

    def test_window_checks_boundaries_and_tagged_output_range(self):
        halt = word(12)
        invalid = [window([halt], first=x, width=y) for x, y in
                   [(0, 1), (-1, 1), (1, -1), (32, 0), (1, 32), (31, 2), ("1", 1), (1, None)]]
        invalid += [window([halt, word(op)]) for op in (3, 4, 10, 11, 32, 48)]
        invalid += [window([halt, word(1, 32)]), window([halt, word(20, a=1, imm=BASE - 8)])]
        # Neither a HALT value nor a second output may silently wrap when
        # converting a raw 64-bit machine word into a signed Pi integer.
        shift = word(16, 3, 1, 2)
        invalid += [window([shift, word(12, a=3)], [1, 62]),
                    window([shift, halt], [1, 62], first=3, width=1)]
        self.check_batch([(q, None) for q in invalid] + [(window([halt], width=2), [0, 0, 0, 0])])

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
