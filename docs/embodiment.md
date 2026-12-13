# Embodied learning

Our goal is for Pi to learn about its own body and its world through action.
It should notice when its abilities change, explain the evidence, and use
what it learned in another task or language. We will test this in simulation.

## Try a lift

Start `./pi` on Linux or `.\pi.cmd` on Windows. In a fresh profile, try

```text
Body predict 5
Body explore
Body name ligero
Body explore
Body name 重い
Body learn
Body means 重い 8
Body choose 5 8
Why?
```

Pi starts uncertain. It follows a sound until it sees the crate, approaches,
reaches, closes its fingers on contact and lifts six units. Nine units overload
the same body. A final attempt at seven narrows its rested limit to six.
Pi can now classify eight as too heavy and choose five. The two words label
the outcomes you showed it. This demonstrates learning two labels from
experience. It does not establish fluency in Spanish or Japanese.

| Command | What happens |
| --- | --- |
| `Body explore` / `Body learn` | Run one trial or finish calibration in up to four trials. Each starts rested. Once the limit is known, both return it without more trials. |
| `Body predict 5` / `Body choose 5 8` | Predict rested liftability or try the heaviest confirmed option in a fresh scene. Pi can abstain. |
| `Body start 12 6` | Place a six-unit crate at station 12. Both numbers range from 1 to 12. Starting a scene preserves previous evidence. |
| `Body auto` | Continue the scene until a lift or overload. Each decision uses the latest observation. |
| `Body right` | Take one step. Other actions are `left`, `reach`, `grip`, `lift`, `lower`, `release`, `retract` and `rest`. |
| `Body status` / `Body sense` / `Body trace` | Read a summary, a JSON observation, or the current scene's recorded actions and observations. |
| `Body name WORD` / `Body means WORD 8` | Label the latest rested lift or overload with one word, then ask if that word applies to a load. |
| `Body memory` | Review the evidence and labels, including those from earlier sessions. |
| `Body adapt 3` / `Body adapt` | After calibration, change the simulated strength to 1–12 and run a check, or recheck the current setting. The check starts fresh scenes. |
| `Body audit` | Inspect the latest check as JSON, including predictions made before each observation. A null prediction means Pi suspended judgment. |
| `Body work 19` / `Body work 19 trace` | Rehearse moving 1–48 units in batches. Get a summary or a JSON record of lifts, recovery and execution costs. The active scene and saved evidence stay unchanged. |

To see fatigue, run `Body start 12 6`, `Body auto`, `Body lower`, then
`Body lift`. The second lift fails. Pi leaves the rested estimate alone.
`Body auto` lets Pi rest, grip again and succeed. Inspect `Body trace`.

After launching Pi once, generate an interactive replay of an isolated first
trial. Open the resulting HTML file locally. The generator uses a temporary
profile and requires no web service.

```sh
python3 tools/body_replay.py out/pi-chat out/body.html
```

On Windows run `python tools/body_replay.py out/pi-chat.exe out/body.html`.

## Change the body and reuse the knowledge

Try these prompts with the original six-unit body.

```text
Body learn
Body work 19
Why?
Body adapt 3
Body audit
Body work 19
Body work 19 trace
```

The first plan uses four lifts. Moving the smallest crate first saves a
rest break. After the change Pi revises the limit to three and takes seven
lifts. The number in `Body adapt 3` sets the simulator's strength. The
[decision rule](../src/pi/bodyadapt.pi) sees only the old estimate and
observations. The user initiates the check. Pi does not yet decide when to
check on its own.

Pi first retests the largest load it could lift, then the smallest one it
couldn't if needed. If the result conflicts with its prediction, Pi repeats
the lift at a different station. It discounts tired attempts and suspends
the update if the two rested observations disagree. Once confirmed, the
change tells Pi which side of its old limit to search. Its [search
policy](../src/pi/bodyprobe.pi) minimizes the expected sum of trials and
overloads with equal weight for each remaining possible limit.

The [batch planner](../src/pi/bodywork.pi) uses the largest confirmed safe
load. It simulates placing a partial crate at different points among full
crates. A lower bound on fatigue lets it stop when no plan with the same
number of lifts can need fewer rests. The controller lowers and releases
each crate before the next arrives at the same station. Energy, heat and
fatigue carry over. The trace counts execution actions and virtual CPU
steps, excluding time spent comparing plans.

Words keep their original meaning. If a word labeled an overload, it still
means too heavy after a strength increase, even when Pi can now lift the
original crate. Existing profiles keep their original format until the first
check. The new format saves the previous boundary trials, the latest audit
outcomes, the active scene and the original evidence behind each word. Pi
replays the audit and checks the results when it loads the profile.

## Five capabilities and the next tests

| Capability | First working version | Next evidence to require |
| --- | --- | --- |
| Movement | [Alternating feet, knees, trunk, coupled arms and grip](../src/pi/bodyworld.pi) on a line | Reach different objects with independent hands and maintain balance on unfamiliar terrain. |
| Senses | Four-cell visibility, directional sound, contact, pressure and joint position | Find an occluded object with misleading cues and report uncertainty when evidence conflicts. |
| Physiology | Energy, heat, fatigue, balance, recovery and confirmation of changed rested strength | Detect gradual changes amid fatigue without an explicit request to recalibrate. |
| Control | [A fixed feedback program](../src/pi/bodymotor.pi) on the Softwell virtual CPU | Learn a new movement strategy and outperform this controller on held-out tasks with the same action budget. |
| Continuity and language | [Replayable experiences](../src/pi/bodymemory.pi), stable labels and transfer to batch plans | Learn when previously useful experience is stale during a task. |

**Next experiment.** Hide the timing of changes inside a stream of jobs.
Give Pi a limited budget for extra checks. Compare a learned decision about
when to recheck with a fixed schedule and checking only after a failed lift.
Measure completed work, missed gains in strength, overloads, recovery delay
and false alarms on unseen schedules. Include long stretches of fatigue alone.

This is a discrete model of one activity. It has no access to real sensors
or actuators. It does not model a complete human body. A persistent record of
experience provides no evidence of subjective awareness or a soul.

## What the tests establish

The [learner](../src/pi/bodymind.pi) assumes a fixed threshold for a rested
body during each calibration. It selects a load between the remaining bounds. Only observed effort
and the outcome of a rested attempt can narrow them. Neither the motor policy
nor the update rule receives the world's hidden strength. The chat body starts
at strength six. The [benchmark](../examples/native/bodycheck.pi) varies it.

- Across 12 strengths, 12 loads and 12 stations the controller completes
  all 1,728 fresh attempts with the expected lift or overload.
- Finding all 12 limits takes 46 attempts versus 89 testing from lightest
  upward. Ascending search is faster for the two weakest bodies.
- Before testing, Pi commits to 12 predictions for each body. All 144 agree
  with the outcomes at new load and station combinations. In 98 cases that
  body had never tried the load. This tests transfer within the same physics.
- The [adaptation test](../tools/test_body_adapt.py) runs all 132 changes and
  12 unchanged pairs under each of two station schedules. Pi gets all 3,456
  follow-up predictions right. Keeping the old limit gives 1,144 errors.
  No unchanged control changes its estimate. All changed cases take at most
  seven trials. Separate controls check fatigue and a one-off contradiction.
- Across the 132 changes on one schedule, search after confirmation costs
  400 trials and 161 overloads. Midpoint search takes 397 trials and 165
  overloads. The benefit under the chosen cost is small.
- The [batch test](../tools/test_body_work.py) checks all 576 combinations
  of 12 strengths and 48 totals. Pi takes 1,323 rests versus 1,494 with full
  crates first. An independent enumeration of every minimum-lift packing
  finds no better rest count under these discrete rules.

Run `./test.sh` or `test.cmd` for the mechanics, controller, independent
[transfer checks](../tools/test_body_transfer.py), chat and replay tests.
Each automatic attempt allows 24 actions and 32 virtual CPU instructions per
decision. The profile keeps up to 64 actions in a scene, the first rested
trial per load and 32 labels. On reload, Pi verifies the checksum and replays
the actions to recover its bounds. `Checkpoint Pi` and `Rollback Pi` include
this record along with the rest of a managed profile.
