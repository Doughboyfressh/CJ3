"""Evaluate a frozen native chat binary on generated tasks in isolated profiles."""
import argparse
from fractions import Fraction
from itertools import product
from pathlib import Path
import random
import subprocess
import tempfile


def chat(binary, root, prompts):
    result = subprocess.run(
        [str(binary)], cwd=root, input="\n".join(prompts) + "\n", text=True,
        capture_output=True, check=True, timeout=40,
    )
    return result.stdout.splitlines()[:-1]  # the chat farewell


def require(lines, expected):
    if expected not in lines:
        raise AssertionError(f"missing {expected!r} in {lines!r}")


def polynomials(binary, root, rng):
    prompts = []
    expected = []
    for _ in range(24):
        a, b, c = rng.sample(range(1, 15), 3)
        prompts.extend([
            f"Calculate -{a}^2+({b}+{c})/3",
            f"Verify identity ({a}x+{b})^2={a*a}x^2+{2*a*b}x+{b*b}",
            f"Verify identity ({a}x+{b})^2={a*a}x^2+{2*a*b}x+{b*b+1}",
            f"Solve ({a}x-{b})({c}x+1)=0",
            f"Differentiate ({a}x+{b})^2",
        ])
        expected.extend([
            str(Fraction(b+c, 3) - a*a),
            "The identity holds for all real x.", "The expressions are not identical.",
            f"x = {Fraction(-1,c)} or x = {Fraction(b,a)}", f"{2*a*a}x + {2*a*b}",
        ])
    actual = chat(binary, root, prompts)
    assert actual == expected, next(((p, x, y) for p, x, y in zip(prompts, actual, expected) if x != y), "missing output")
    return len(prompts)


def sensors(binary, root, rng):
    benches = root / "examples/native/benches"
    benches.mkdir(parents=True)
    path = benches / "instrument.bench"
    for run in range(12):
        # A nuisance port changes while the reference remains zero. Every
        # control name and port ordering comes from the case generator.
        good = run % 2
        controls = rng.sample(["pull", "prime", "rotate", "press", "slide", "lock"], 2)
        a, b = controls
        partial = "01" if good == 0 else "10"
        path.write_text(
            f"reset idle witness flag\nidle 00/0 {a} armed {b} idle\n"
            f"armed {partial}/0 {a} armed {b} ready\nready 11/1 {a} armed {b} ready\n"
        )
        if run:
            # Every revised definition must discard the prior calibration.
            with path.open("a") as stream:
                stream.write("\n" * run)
        prompt = ["Find a way to turn on instrument."]
        lines = chat(binary, root, prompt)
        require(lines, f"Matched channel {good+1} to flag across 32 simulated traces.")
        require(lines, f"plan {a} {b}")
        require(chat(binary, root, prompt), f"Reused channel {good+1} for flag from the saved calibration.")
    path.write_text("reset idle witness flag\nidle 00/0 go on\non 11/1 go on\n")
    lines = chat(binary, root, ["Find a way to turn on instrument."])
    assert any("could not establish a unique sensor" in line for line in lines)
    assert not any(line.startswith("plan ") for line in lines)
    return 13


def estimates(binary, root, rng):
    for case in range(12):
        # Invent unit names. No example or rule for them exists in the repo.
        unit = "item" + chr(ord("a")+case)
        group = "group" + chr(ord("a")+case)
        n, d = rng.randint(1, 15), rng.randint(1, 15)
        sizes = rng.sample(range(1, 9), 3)
        lessons = [f"I counted {k*n} {unit} in {k*d} {group}." for k in sizes]
        chat(binary, root, lessons)
        anchor = rng.randint(15, 40)
        lines = chat(binary, root, [f"About how many {unit}?", f"Assume {anchor} {group}.", "Why?"])
        require(lines, f"Estimated {Fraction(anchor*n,d)} {unit} from the assumptions.")
        assert "inferred from 3 distinct" in lines[-1]
        lines = chat(binary, root, [f"Assume {anchor} {unit}.", f"About how many {group}?"])
        require(lines, f"Estimated {Fraction(anchor*d,n)} {group} from the assumptions.")
        lines = chat(binary, root, [f"I counted {10*n+1} {unit} in {10*d} {group}.",
                                    f"Assume {anchor} {group}.", f"About how many {unit}?"])
        assert any("disagree with a constant rate" in line for line in lines)
        assert "need more information" in lines[-1]
    return 12


def instruments(binary, root, rng):
    folder = root / "examples/native/measurements"
    folder.mkdir(parents=True)
    path = folder / "first.measure"
    second = folder / "second.measure"
    settings = [1, 3, 4, 5, 6, 7, 9, 10, 11, 12, 14]
    for case in range(9):
        degree = case % 3 + 1
        coeff = rng.sample(range(1, 9), degree+1)

        def law(x):
            return sum(a * x**i for i, a in enumerate(coeff))

        path.write_text("batches | blanks\n" + "".join(f"{x} {law(x)}\n" for x in settings))
        second.write_text("blanks | items\n" + "".join(f"{x} {3*x}\n" for x in settings))
        # Neither target appears among the settings. Pi must find the two
        # pertinent instruments, acquire its own examples, and resume.
        prompts = ["How many items in 8 batches?", "Why?"]
        lines = chat(binary, root, prompts)
        require(lines, f"Estimated {3*law(8)} items from the assumptions.")
        assert any(line.startswith("Measured ") for line in lines)
        assert any("first.measure" in line for line in lines)
        lines = chat(binary, root, ["How many items in 13 batches?",
                                    "Calculate items(blanks(13))"])
        require(lines, f"Estimated {3*law(13)} items from the assumptions.")
        require(lines, str(3*law(13)))
        assert not any(line.startswith("Measured ") for line in lines)
        symbolic = chat(binary, root, [f"Verify identity items(blanks(x))=3*("
                                       + "+".join(f"{a}*x^{i}" for i, a in enumerate(coeff)) + ")"])
        require(symbolic, "The identity holds for all real x.")
    # Change the apparatus to a response outside the model family.
    path.write_text("batches | blanks\n" + "".join(f"{x} {2**x}\n" for x in settings))
    lines = chat(binary, root, ["How many items in 8 batches?"])
    assert "need more information" in lines[-1]
    assert not any(line.startswith("Estimated ") for line in lines)
    return 10


def arguments(binary, root, rng):
    for case in range(10):
        a, b, c = rng.sample(["mist", "glow", "buzz", "motion", "spark", "flow"], 3)
        lines = chat(binary, root, [
            f"Check argument: If {a} then {b}. If {b} then {c}. {a}. Therefore {c}.",
            f"Check argument: If {a} then {b}. {b}. Therefore {a}.",
            f"Check argument: {a}. Not {a}. Therefore {c}.",
            f"Check argument: {a} or {b}. Not {a}. Therefore {b}.",
        ])
        require(lines, "The conclusion follows from the stated premises.")
        require(lines, f"Counterexample: {a} = false, {b} = true. Every premise is true and the conclusion is false.")
        require(lines, "The premises are inconsistent.")
        assert lines.count("The conclusion follows from the stated premises.") == 2
    return 40


def sourced_answers(binary, root, rng):
    chat(binary, root, ["According to Fieldbook, Kiri is a glider.",
                        "According to Survey, a glider is a vessel.",
                        "According to Handbook, a vessel can float.",
                        "According to Unrelated, a pump can turn."])
    for question, expected in [("Can Kiri float?", "Yes, Kiri can float."),
                               ("Is Kiri a vessel?", "Yes, Kiri is a vessel.")]:
        lines = chat(binary, root, [question])
        require(lines, expected)
        require(lines, "Fieldbook | Kiri is a glider.")
        require(lines, "Survey | a glider is a vessel.")
        assert not any("Unrelated" in line for line in lines)
    chat(binary, root, ["According to Dockside, Kiri cannot float."])
    lines = chat(binary, root, ["Can Kiri float?"])
    require(lines, "The available statements support conflicting answers.")
    require(lines, "Dockside | Kiri cannot float.")
    require(lines, "Handbook | a vessel can float.")
    return 3


def probabilities(binary, root, rng):
    # Enumerate complete case records independently of Pi's bound formulas.
    # One completion can assign different labels to cases in the same group.
    questions = [
        ("fault given signal", lambda f, s: f, lambda f, s: s),
        ("signal given fault", lambda f, s: s, lambda f, s: f),
        ("fault or signal given not signal", lambda f, s: f or s, lambda f, s: not s),
        ("fault and not fault given signal", lambda f, s: f and not f, lambda f, s: s),
        ("fault or not signal", lambda f, s: f or not s, lambda f, s: True),
    ]
    for run in range(16):
        prompts, domains = [], []
        for group in range(2):
            f, s = rng.choices([None, False, True], k=2)
            count = rng.randint(0, 2)
            labels = [("" if v else "not ") + k for k, v in [("fault", f), ("signal", s)] if v is not None]
            prompts.append(f"Cohort trial | group {group} | {count} | " + (", ".join(labels) or "unknown"))
            allowed = [(a,b) for a,b in product([False,True], repeat=2)
                       if (f is None or f == a) and (s is None or s == b)]
            domains.extend([allowed] * count)
        chat(binary, root, prompts)
        for phrase, event, condition in questions:
            possible = set()
            empty = False
            for cases in product(*domains):
                denomin = sum(condition(f,s) for f,s in cases)
                if denomin:
                    possible.add(Fraction(sum(event(f,s) and condition(f,s) for f,s in cases), denomin))
                else:
                    empty = True
            lines = chat(binary, root, [f"Probability of {phrase} in trial?"])
            if not possible:
                assert lines[0].startswith("The probability is undefined"), (lines, prompts)
                continue
            lo, hi = min(possible), max(possible)
            expect = (f"Recorded probability: {lo}." if lo == hi else
                      f"The recorded labels allow probabilities from {lo} to {hi}.")
            assert lines[0].startswith(expect), (lines, prompts, expect)
            assert ("could also be empty" in lines[0]) == empty

    lines = chat(binary, root, [
        "Cohort demo | known | 2 | signal, fault", "Cohort demo | clear | 18 | signal, not fault",
        "Cohort demo | unreviewed | 5 | signal", "Probability of fault given signal in demo?",
        "Calculate 8*7", "What do you need?", "6 of them", "Three of them",
    ])
    require(lines, "The recorded labels allow probabilities from 2/25 to 7/25.")
    require(lines, "Give a count from 0 through 5.")
    require(lines, "Recorded probability: 1/5.")
    require(chat(binary, root, ["Probability of fault given signal in demo?"]), "Recorded probability: 1/5.")
    # Revising the underlying group supersedes its old answers.
    lines = chat(binary, root, ["Cohort demo | unreviewed | 10 | signal, not fault",
                                "Probability of fault given signal in demo?"])
    require(lines, "Recorded probability: 1/15.")
    lines = chat(binary, root, [
        "Cohort demo | unreviewed | 5 | signal",
        "Is the probability of fault given signal in demo above 5%?",
        "What do you need?", "Is the probability of fault given signal in demo at least 20%?",
        "3 of them", "Is the probability of fault given signal in demo above 20%?",
    ])
    require(lines, "Yes. The recorded labels allow probabilities from 2/25 to 7/25.")
    require(lines, "There is no pending goal observation.")
    require(lines, "The missing labels can change the decision. The recorded labels allow probabilities from 2/25 to 7/25.")
    require(lines, "Yes. Recorded probability: 1/5.")
    require(lines, "No. Recorded probability: 1/5.")
    # Neither marginal alone determines XOR. Pi must ask, split, ask again,
    # and preserve the joint counts in a new process.
    xor = "(glow or hum) and not (glow and hum)"
    lines = chat(binary, root, ["Cohort panel | samples | 4 | unknown",
                                f"Probability of {xor} in panel?", "2 of them", "1 of them", "2 of them"])
    require(lines, "Recorded probability: 3/4.")
    require(chat(binary, root, [f"Probability of {xor} in panel?"]), "Recorded probability: 3/4.")
    return 88


def shared_evidence(binary, root, rng):
    names = rng.sample(["Rilo", "Mavo", "Sela", "Tavi", "Pelu"], 2)
    a, b = names
    lines = chat(binary, root, [
        f"According to Inventory, {a} is a skimmer.",
        "According to Guide, a skimmer can glide.",
        f"Case survey | {a} | enrolled", f"Case survey | {b} | enrolled",
        "Is the probability of can glide given enrolled in survey above 60%?",
        "According to Almanac, a barge has a rudder.",
        f"According to Fieldlog, {b} cannot glide.",
    ])
    require(lines, "The missing labels can change the decision. The recorded labels allow probabilities from 1/2 to 1.")
    require(lines, "No. Recorded probability: 1/2.")
    assert sum(line.startswith("The missing labels") for line in lines) == 1
    assert not any(line.startswith("Almanac |") for line in lines)
    lines = chat(binary, root, [f"According to Recheck, {a} cannot glide.",
                                "Probability of can glide given enrolled in survey?", "Why?"])
    require(lines, "The recorded labels allow probabilities from 0 to 1/2.")
    require(lines, f"Sources disagree about {a.lower()}: can glide.")
    require(lines, "Guide | a skimmer can glide.")
    return 2


def shared_instruments(binary, root, rng):
    meters = root / "examples/native/measurements"
    benches = root / "examples/native/benches"
    (meters / "new-meter.measure").write_text("turns | marks\n1 5\n2 10\n3 15\n")
    (benches / "new-dial.bench").write_text("reset idle\nidle 0 click ready\nready 1 click ready\n")
    listed = chat(binary, root, ["List instruments"])
    require(listed, "measure/new-meter: turns -> marks")
    require(listed, "bench/new-dial: trace (click) -> binary reading")
    for setting in [1, 2, 3]:
        require(chat(binary, root, [f"Read instrument measure/new-meter | {setting}"]),
                f"{setting} turns -> {setting*5} marks")
    # All three manual observations are available to a fresh autonomous turn.
    lines = chat(binary, root, ["How many marks in 8 turns?"])
    require(lines, "Estimated 40 marks from the assumptions.")
    assert not any(line.startswith("Measured ") for line in lines)
    require(chat(binary, root, ["Read instrument bench/new-dial | click"]),
            "Simulated reset, then click and measured 1.")
    lines = chat(binary, root, ["Find a way to turn on new dial."])
    require(lines, "evidence: Recalled reset, then click with measured outcome 1.")
    require(lines, "plan click")
    return 2


def inventory(binary, root, rng):
    verb = rng.choice(["daxed", "pelled", "zorped"])
    cases = [
        ("I have eighteen screws and get seven more. How many screws do I have now?", "25 screws available."),
        ("We have 18 screws. Seven more were promised. How many can we use now?", "18 screws available."),
        ("How many screws do I have?", "25 screws available."),
        ("How many screws do we have?", "18 screws available."),
        ("Why?", "7 screws were expected. The available count stayed at 18."),
        ("3 screws arrived.", "21 screws available."),
        ("They just arrived.", "25 screws available."),
        ("They just arrived.", "There is no outstanding delivery to settle."),
        ("We expect two more.", "25 screws available."),
        ("They were canceled.", "25 screws available."),
        ("We have two crates.", "2 crates available."),
        ("We expect five crates.", "2 crates available."),
        ("We expect four screws.", "25 screws available."),
        ("They arrived.", "Which delivery? Name the quantity and item."),
        ("Four screws were canceled.", "25 screws available."),
        ("They just arrived.", "7 crates available."),
        ("Assume 3 pins per 1 screws.", "Assumption recorded."),
        ("Using our inventory, how many pins?", "Estimated 75 pins from the assumptions."),
        (f"2 screws were {verb}.", "How many screws are on hand after that event?"),
        ("How many screws do we have?", "I need a fresh count of screws after the last event."),
        ("What do you need?", "How many screws are on hand after that event?"),
        ("We now have 23 screws.", "23 screws available."),
        (f"4 screws were {verb}.", "How many screws are on hand after that event?"),
        ("We now have 19 screws.", "19 screws available."),
    ]
    assert chat(binary, root, [p for p, _ in cases]) == [answer for _, answer in cases]
    # Another process, item, owner and quantity. Contradict the inferred
    # effect and verify that the resulting uncertainty survives a restart.
    cases2 = [
        ("I have twelve batteries.", "12 batteries available."),
        (f"Three batteries were {verb}.", "9 batteries available."),
        ("I now have fifteen batteries.", "15 batteries available."),
    ]
    expected = [answer for _, answer in cases2]
    question = f"How many batteries were on hand immediately before 3 were {verb}?"
    expected.append(f"I started from 12 and predicted 9 using '{verb}'. You observed 15. " + question)
    assert chat(binary, root, [p for p, _ in cases2]) == expected
    assert (root / "out/chat_neuron.log").read_text().splitlines()[-1] == "1"
    require(chat(binary, root, ["I have 30 bolts.", f"Six bolts were {verb}."]),
            "How many bolts are on hand after that event?")
    # The correction concerns an earlier count. Its confirmation should
    # recover the transferable rule without changing today's stock.
    lines = chat(binary, root, ["I have 40 washers.", "What do you need?", "eighteen",
                                "How many washers do I have?", f"Six washers were {verb}."])
    assert lines == ["40 washers available.", question,
                     f"Starting at 18 and ending at 15 gives a change of -3. The checked counts support using '{verb}' again.",
                     "40 washers available.", "34 washers available."]
    # If the original starting count is confirmed, the discrepancy remains.
    lines = chat(binary, root, ["We have 20 coins.", f"Five coins were {verb}.",
                                "We now have 25 coins.", "The starting count was 20."])
    require(lines, f"Starting at 20 and ending at 25 gives a change of 5. I will ask for an observed count before relying on '{verb}'.")
    lines = chat(binary, root, ["What do you need?", "We have 10 pins.", f"Two pins were {verb}."])
    assert lines == ["There is no pending goal observation.", "10 pins available.",
                     "How many pins are on hand after that event?"]
    # An inferred count is unsuitable as training evidence for a new verb.
    # The legacy journal format must still work, and a torn record is ignored.
    journal = root / "out/stock_effects.txt"
    with journal.open("a") as stream:
        stream.write("\nlifted|2|1|end\nlifted|4|1|end\nlifted|check|pins|3")
    lines = chat(binary, root, ["We have 10 pins.", "Two pins were lifted.",
                                "Three pins were nudged.", "We now have 15 pins."])
    require(lines, "The starting count of 12 was inferred. You observed 15 afterward. How many pins were on hand immediately before 3 were nudged?")
    lines = chat(binary, root, ["We have 6 pins.", "Two pins were nudged.", "We now have 8 pins.",
                                "Four pins were nudged."])
    assert lines[-1] == "How many pins are on hand after that event?"
    lines = chat(binary, root, ["What do you need?", "12", "I have 9 washers.", "Six washers were nudged."])
    assert lines[-1] == "15 washers available."
    return len(cases) + len(cases2) + 25


def sharing(binary, root, rng):
    phrase = "split the rest equally"
    prompt = f"I put 7 of my 43 tokens aside. If 3 friends {phrase}, how many tokens does each friend receive?"
    learned = chat(binary, root, [prompt, "It means total / (people - people).",
                                  "It means divide what's left by the number of people."])
    assert learned[0].startswith("What does 'split the rest equally' mean")
    assert learned[1].startswith("Give an arithmetic expression") and learned[2] == "12"
    for item, group in [("cards", "players"), ("apples", "neighbors"), ("pins", "teams")]:
        total, reserved, people = rng.randint(35, 80), rng.randint(2, 9), rng.randint(2, 7)
        task = f"We have {total} {item}. Set {reserved} aside. If {people} {group} {phrase}, how many each?"
        assert chat(binary, root, [task]) == [str(Fraction(total - reserved, people))]
    other = prompt.replace(phrase, "use the reserve only")
    assert chat(binary, root, [other, "It means reserved / people."])[-1] == "7/3"
    assert chat(binary, root, [prompt, other]) == ["12", "7/3"]
    return 9


def demonstrations(binary, root, rng):
    # No target formula is supplied; the audio and print examples place
    # the same three quantities in different positions.
    audio = "across {} tracks distribute {} seconds keeping {} seconds spare"
    print_job = "reserve {} sheets from {} sheets for {} printers"
    source = "Example: from 43 tokens reserve 7 for later then share among 3 players => (43-7)/3"
    chat(binary, root, [source])
    cold = chat(binary, root, [audio.format(7, 89, 5)])
    assert cold != ["12"]
    require(chat(binary, root, ["Example: " + audio.format(4, 53, 5) + " => 12"]), "Recorded the example with result 12.")
    require(chat(binary, root, ["Example: " + print_job.format(7, 47, 5) + " => 8"]), "Recorded the example with result 8.")
    tasks, expected = [], []
    for _ in range(16):
        n, spare, k = rng.randrange(45, 90), rng.randrange(2, 10), rng.randrange(2, 8)
        tasks.extend([audio.format(k, n, spare), print_job.format(spare, n, k)])
        expected.extend([str(Fraction(n-spare, k))] * 2)
    assert chat(binary, root, tasks) == expected
    # Infer two rules from output-only demonstrations in source domains.
    # No operation name or arithmetic expression is supplied.
    prompts = ["Example: join 8 plums with 3 plums => 11",
               "Example: join 9 plums with 2 plums => 11",
               "Example: tile a 7 by 3 rectangle => 21",
               "Example: tile a 4 by 8 rectangle => 32",
               "Example: combine 2 racks with 2 channels => 4",
               "combine 6 racks with 4 channels", "22"]
    lines = chat(binary, root, prompts)
    require(lines, "Two or more calculations fit. What is the answer to: combine 11 racks with 2 channels?")
    assert lines[-1] == "24"
    assert chat(binary, root, ["combine 8 racks with 3 channels"]) == ["24"]
    chat(binary, root, ["Example: " + audio.format(4, 53, 5) + " => 15"])
    assert chat(binary, root, [tasks[0],tasks[1]]) == ["My learned calculations do not fit all the examples.",expected[1]]
    return len(tasks) + 6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--seed", type=int, default=7103)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    binary = args.binary.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "out").mkdir()
        for check in (polynomials, sensors, estimates, instruments, arguments, sourced_answers, probabilities, shared_evidence, shared_instruments, inventory, sharing, demonstrations):
            count = check(binary, root, rng)
            print(f"{check.__name__}: {count} cases passed", flush=True)


if __name__ == "__main__":
    main()
