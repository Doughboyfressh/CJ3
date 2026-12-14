# The Pi language

Pi is a compiled language written in itself. The [compiler](examples/pic.pi) builds itself
and generates x64 executables for Windows and Linux. Each native executable includes
[Pi's runtime](examples/native/rt.pi). The compiler can also emit a Softwell guest module
for the virtual CPU. The native host supplies its memory and runs its instructions.

## Building and testing

```
build.cmd                     build out\pic.exe (the compiler) from examples\pic.pi
build.cmd prog.pi             compile prog.pi -> out\prog.exe
build.cmd prog.pi out.exe     compile prog.pi -> out.exe
build.cmd reseed              after editing pic.pi or rt.pi: run the tests, then make the new compiler the seed
test.cmd                      the test suite
```

On Linux the same five are `./build.sh`, `./build.sh prog.pi`, `./build.sh prog.pi out/name`, `./build.sh reseed`
and `./test.sh`; programs are `out/prog`, and the seed is `seed/pic`.

- On Windows, `seed\pic.exe` starts each build. This compiler rebuilds itself byte for byte from
  `examples\pic.pi`.
- The checks in `test.cmd` include the following steps.
  - Build the compiler three times and check that the last two builds are identical.
  - Compile the programs with golden files in `examples\native\golden\` and compare the outputs
    byte for byte.
- A compiled program prints what `main` returns, then exits 0. `fail(msg)` prints the message and exits 1.
- **Two systems, one source.** `pic SOURCE OUTPUT` compiles for the system it runs on; a third word, `windows` or
  `linux`, compiles for that one instead. The two compilers are the same program:
  - The Windows compiler cross-compiles the Linux compiler byte for byte, and the other way round; both suites
    check it.
  - A Linux program is a static ELF file with no libraries: the runtime calls the kernel directly.
  - `platform()` is `"linux"` or `"windows"`, the system the program was compiled for.
  - File paths are written the same on both: on Linux a `\` in a path is read as `/`.
  - `listdir` gives names in the same order on both (as Windows sorts them).
  - `rt_now()` is local time on both; Linux reads the zone from `/etc/localtime`.
  - `spawn` starts a program by its path; a bare name (`"python3 x.py"`) goes to `/bin/sh` on Linux.
  - On Linux, `screen` reads a 64 × 64 simulated desktop and `http` supports plain HTTP.
    On Windows, `screen` reads the desktop and `http` uses WinHTTP for HTTP and HTTPS.

## Softwell targets

Use `pic SOURCE OUTPUT softwell [BASE]` for a [guest program](docs/shared-tasks.md#host-programs-and-softwell-guests).
The output is a `.sw` image without the native runtime. Its default load address is
4,096 in virtual RAM. In chat, `List guests` shows the standalone guest sources.
Pi also assembles short [register programs](docs/softwell.md#live-simulation) for decisions,
body movements and world updates.

On both Windows and Linux, the native runtime provides 512 MiB of virtual RAM,
a 1 GiB virtual SSD with 4 KiB pages, 16 KiB of tensor memory (TMEM), a 32-byte bus
and 256 simulated SMs. Ask `Check the chip` for the device limits. The
[TypeScript model](softwell/README.md) uses smaller memories for its examples.

### Native kernels and costs

For every `n > 0`, loading `n` bytes costs `P = ceil(n/4)` cycles. Transferring them on the bus
costs `B = ceil(n/32)` cycles. These values satisfy `B ≤ P ≤ 8B`. A program of 1,684 bytes
takes 421 cycles to page in and 53 on the bus. A launch adds the bus time for the bytes it touches.

`tred` writes its sum into TMEM. `srow` copies a shared row of at most 1,024 floats into that
TMEM once. `mvf32` does that for float weights and double vectors, and widens the float32 sum.
`mvq8` uses Q8_0 blocks of 34 bytes. Each block holds one binary16 scale and 32 signed bytes.
The kernel sums 32 products in float32 and applies the scale once. The vector is the same shared
row. `mvq4` uses 144-byte Q4_K blocks of 256 weights with binary16 `d` and `dmin`, 6-bit scales
and mins, and nibbles. Each group of 32 sums `q*x` and `x` in float32, then adds
`(d*scale)*sum_q + (-dmin*min)*sum_x`. That total matches the warp when the products fit the
float32 mantissa. `mvq6` uses 210-byte Q6_K blocks of 256 weights. The kernel combines a nibble
with two high bits, subtracts 32, then multiplies by one of 16 signed scales and a binary16 `d`.
The 16 products that share a scale are one float32 sum.

`mxf32` reads the expert table. Launch row `r` is local row `r mod rpe` of expert `E[r / rpe]`,
and the input is vector `(r / rpe) / xd`. The dot is the same float32 sum. A vector already in
TMEM is not read again. `mxq8` is that table with the Q8_0 dot. `mxq4` is that table with the
Q4_K dot. `mxq6` is that table with the Q6_K dot.

`vadd` is one double per thread, `Y = A + B` with `add.rn.f64`. A thread at or past `n` writes
nothing. `silumul` is `silu(G) * U` on that same index, and `silu` is `x / (1 + exp(-x))` with
the listing's exp series. `rmsn` uses one block per vector. Eight warps stride by 256 and reduce
squares with a float32 butterfly. The warp sums add in float64. The output is
`Y = X * rcp(sqrt(sum/n + 1e-6)) * W` with `W` float32. Those nine doubles are 72 bytes. `gnorm` applies
the same reciprocal square root and then `silu(Z)` to one head of 128, in place. `amax` returns
the largest value in a block of 1,024 and the first index that holds it. `ablate` removes a
token's part along a direction, and the scale is a percent. `capd` stores `X - H` of the tokens
on the stride, as float32.

`qkprep` processes one head of 256 with the reciprocal square root over 256, a float32 weight,
and a rope rotation of the first 64 dimensions. `attn` scores that head against the cached keys,
takes the softmax, and multiplies by the sigmoid of the gate. `tokin` decodes one embedding row,
Q4_K or Q6_K, into 2,048 doubles, and writes the position's rope. `tokinT` is that decode for
several tokens, one block each. `route` is the softmax over 256 experts and the eight largest,
ties broken by the smaller index. `attn2` scores one split of a head in float32, and `acomb`
merges the splits and applies the gate. `ex2(0)` is 1. `conv` keeps a 192 KB history on the SSD
and `combine` keeps eight expert rows there. The chip holds one 4 KiB page of that SSD. `dnet4`
keeps the 32 heads, 4 MB, on the SSD. One zero token runs every convolution channel, all 32
heads, the router, and every expert element. A zero stays zero. The older `dnet` launch returns
`-400`.

An allocation past the end of RAM returns `-700`, and a program past the end of the SSD returns
`-800`. `gpu for`, `gpu_mm`, `gpu_seq`, `rt_gpu_seqw`, and `rt_gpu_dotmax` run here.
`rt_gpu_launch` runs the audio, picture, training, and volume kernels. `exp2(0.5)` is the f32
bits `1068827891`. A shade call and a CUDA `.shared` array return `-400`. The host simulates the
GPU. Sending arbitrary PTX to `gpu_run` returns `-400`.

## Syntax

```pi
import "lib.pi"                       # another file's skills, read once, relative to this file

skill name(a, b) -> Any {             # a function; main() is the program's entry
  let x = a + 1                       # bind; inside a block it rebinds the outer name
  if x > 2 { return x } else if x == 2 { return 0 } else { do fail("too small") }
  for item in [1, 2, 3] { let x = x + item }
  for i in range(0, 10) { let x = x + i }
  while x < 100 { let x = x * 2 }
  let f = fn(y) => y * x              # a function value; it captures the names it uses, by value
  let g = fn(y) { return y + 1 }
  return {"total": f(2), "items": [a, b], "label": "x is " ++ x}
}
```

| Form | Meaning |
|---|---|
| `42`, `3.14`, `1.5e3` | an integer, a real |
| `"text"` | text, ASCII, escapes `\n \t \r \" \\ \/` |
| `[a, b]`, `{"k": v}` | lists, maps (keys are quoted text in a literal) |
| `null`, `true`, `false` | `true` and `false` are the integers 1 and 0 |
| `x[i]`, `m["k"]` | indexing; a negative list index counts from the end; a missing one is `null` |
| `+ - *` | arithmetic, integer if both sides are integers, else real |
| `/` | division, always real (`6 / 2` is `3.0`) |
| `//`, `%` | floored division and remainder |
| `^` | power (integer exponent) |
| `++` | joining: lists with lists, anything else as text (`"n = " ++ 5`) |
| `== != < <= > >=`, `and or not` | comparison (1 == 1.0), short-circuit logic |
| `fn(a) => e`, `fn(a) { ... }` | function values; call one as `f(x)` |

### Restricting calls

```pi
reach { direct publish from save_checked restore_fixture }
```

The compiler accepts a direct call to the application skill `publish`
only inside one of the two named top-level skills. A caller cannot take
its address or pass it as a value. A nested function has no permission
of its own, even inside an allowed caller. A local variable can still
shadow the name when used as a value.

Each protected skill needs one declaration and at least one distinct
caller name. The target must be present in the build. A caller may be
absent, so several executables can import the same module. The rule
applies to native and Softwell targets. It excludes `main`, builtins,
raw primitives and compiler-generated runtime helpers as targets.
Other declarations such as `reach { folders "out" }` remain informational.

This checks names within one compilation. The repository audit also
checks the source file defining each protected skill. Neither check
restricts arbitrary operating system calls.

## Words

| Area | Words |
|---|---|
| Data | `len str num contains put append slice chars ord keys values has get split join trim lower upper reverse sort sum abs min max format range` |
| Functions | `map(xs, f)` `filter(xs, f)` `reduce(xs, f, start)` `apply(f, args)` |
| Math | `sqrt floor ceil round exp log log10 log2 sin cos tan atan` |
| Files and the command line | `read_file write_file print arg input` (`input()` is the next line of standard input, null at the end) |
| Memory | `mark() release(m, keep) memused()` |
| Values | `typeof(x)` -- "null" "text" "list" "map" "int" "fn" "real" |
| Stopping | `fail` |

Some words behave in ways worth knowing:
- `contains(text, part)` ignores case; `contains(map, k)` is `null`; `contains(list, x)` is membership.
- `has(x)` is `x != null`. `get` works like indexing, but `get(text, i)` gives `null`.
- `split(s)` splits on whitespace runs. `split(s, sep)` keeps empty pieces. `join(xs)` and `join(xs, sep)`
  write each item as text.
- `sort` is stable: two numbers sort by value, anything else by its text.
- `min` and `max` take any number of arguments. They give the first extreme among the numbers, or `null` if
  there are none.
- `format("{} has {}", a, b)`: each `{}` takes the next value as text.
- `num(text)` reads an integer (decimals are not read yet).
- `round` rounds half to even.
- `sqrt` and `round` are exact. `exp`, `log`, `sin`, `cos`, `tan` and `atan` are Pi's own series, accurate to
  about 1e-12. `sqrt` or `log` of a value out of range gives `null`.
- `str` of a real prints a whole number like an integer; otherwise it rounds to six decimals.
- `write_file(path, text)` writes text; `write_file(path, [byte, ...])` writes raw bytes. `arg(k)` is the k-th
  command-line word.

## Modules and programs (`examples/native/`)

| File | What it is |
|---|---|
| `rt.pi` | the runtime |
| `seqlib.pi` | a sequence solver: polynomial (finite differences), geometric, order-2 recurrences |
| `eqlib.pi` | an equation solver: evaluate an expression, or solve a linear or quadratic equation for x |
| `answer.pi` | `answer(s)` sends a comma list of numbers to the sequence solver and anything else to the equation solver |
| `dreamlib.pi` | program induction: an integer op language with learned macros, exhaustive search, a PRNG, held-out checks |
| `dream.pi` | Pi invents problems, hides them, rediscovers them, and verifies on unseen inputs |
| `grow.pi` | compounding: macros learned from easy dreams solve hard problems the base ops cannot reach |
| `rounds.pi` | the library over rounds: macros of macros, reach on a fixed held-out set growing round by round |
| `curious.pi` | curiosity vs a control: frontier dreams and greedy-cover macro choice, against frequency, over 3 seeds |
| `regions.pi` | region memory checked: identical results, kept values survive, ~470x less memory kept |
| `logic.pi` | the reasoning engine: facts and rules as Pi data (`"?x"` variables), backward chaining, built-ins (eq neq lt le add sub mul not); `ask holds values_of` |
| `english.pi` | English as a front end: grammar as data (typed-slot patterns), morphology, closed-class words, prior-knowledge rules; reading to engine terms, writing back, round-trip check |
| `agent.pi` | Pi the agent: reads lines, decides statement vs question, reasons, replies in English, self-checks every learned fact, refuses contradictions, remembers in a memory file (`out\agent.exe [memory-file]`) |
| `tonguelib.pi` | a language learned from examples, with nothing trained: ordered rules `pattern -> template` whose variables stand for phrases (`$1 twice -> $1 $1`), made by compression (the smallest rule that holds for everything heard, a sentence known by heart standing above it as its exception; two rules that differ by a word become one with a variable; a sentence kept whole is explained again later) and never allowed to misread what was heard; a word learned from one sentence; a sentence that reads two ways is read the way its phrases have been seen to fit |
| `tongue.pi` | its measure: SCAN (20,910 commands, made from the published grammar) learned from the commands of four words or fewer, asked every held-back split; a made-up language from 14 examples; `curve` for how few examples are enough |
| `heed.pi` | English instructions for the mind's tasks: the names of practised tasks and the programs the mind found for them become a language; instructions never practised are read as programs and run with no examples (three rounds, told then shown); shown examples for one it missed, Pi checks its reading against them and mends it -- the order of the steps, a new word, a word that means something else here -- before it searches; a new word is learned from one sentence |
| `fib loops primes math bench data closures words reals mathx matht seq equation answer` | the tested programs |

## How it runs

- **Values.** An integer n is the machine word 2n+1 and `null` is 0. Text, lists, maps, function values and
  reals are pointers to runtime objects.
- **Code.** It is position-independent, with r15 pointing at the data section. On Windows the executable has
  two sections, `.text` (read and execute) and `.data` (read and write), and imports from kernel32 only.
- **Memory.** It comes from a bump allocator with no garbage collector. Regions give it back:
  - `let m = mark()` remembers the allocation point. `let v = release(m, v)` frees everything allocated since
    the mark, keeping only `v` (deep-copied down to the mark, every kind including functions).
  - No other value made since the mark may be used after the release.
  - `memused()` is the heap in use, in bytes.
- **Known limits.**
  - Dividing an integer by zero stops the program.
  - The runtime is x64 only (Windows and Linux).

## Not yet in Pi

The retired interpreter also had these, kept as Rust source in `pi_removed` and to be rewritten in Pi:
- ARC solving
- the knowledge stores (`fact entity facts holders article relation`)
- web, browser and desktop control
- the language words (`read parse learn say understand generate`)
- the `formula zebra pick program` solvers
- units and quantities
- `try`/`catch`
- the `type rule decide law tool agent memory knowledge` declarations
- a real exponent in `^`, `atan2`, `hypot`, `asin acos sinh cosh tanh`

The `.pi` files directly in `examples/` (other than `pic.pi`) were written for the interpreter and do not
compile yet.
