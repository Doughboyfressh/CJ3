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

## Five capabilities and the next tests

| Capability | First working version | Next evidence to require |
| --- | --- | --- |
| Movement | [Alternating feet, knees, trunk, coupled arms and grip](../src/pi/bodyworld.pi) on a line | Reach different objects with independent hands and maintain balance on unfamiliar terrain. |
| Senses | Four-cell visibility, directional sound, contact, pressure and joint position | Find an occluded object with misleading cues and report uncertainty when evidence conflicts. |
| Physiology | Energy, heat, fatigue, balance and recovery in simulation units | Distinguish temporary exhaustion from a lasting change of strength on unseen sequences. |
| Control | [A fixed feedback program](../src/pi/bodymotor.pi) on the Softwell virtual CPU | Learn a new movement strategy and outperform this controller on held-out tasks with the same action budget. |
| Continuity and language | [Replayable experiences](../src/pi/bodymemory.pi), a rested limit, and user-taught labels | Retain useful experience across sessions, revise stale beliefs, and use a learned concept in a different task. |

**Next experiment.** Change strength partway through a session without
announcing it. Compare Pi with a controller that keeps the original estimate.
Measure recovery trials, unnecessary overloads and false changes after fatigue
alone. Keep every prediction and test on sequences withheld from development.

This is a discrete model of one activity. It has no access to real sensors
or actuators. It does not model a complete human body. A persistent record of
experience provides no evidence of subjective awareness or a soul.

## What the tests establish

The [learner](../src/pi/bodymind.pi) assumes a fixed threshold for a rested
body. It selects a load between the remaining bounds. Only observed effort
and the outcome of a rested attempt can narrow them. Neither the motor policy
nor the update rule receives the world's hidden strength. The chat body has
strength six. The [benchmark](../examples/native/bodycheck.pi) varies it.

- Across 12 strengths, 12 loads and 12 stations the controller completes
  all 1,728 fresh attempts with the expected lift or overload.
- Finding all 12 limits takes 46 attempts versus 89 testing from lightest
  upward. Ascending search is faster for the two weakest bodies.
- Before testing, Pi commits to 12 predictions for each body. All 144 agree
  with the outcomes at new load and station combinations. In 98 cases that
  body had never tried the load. This tests transfer within the same physics.

Run `./test.sh` or `test.cmd` for the mechanics, controller, independent
[transfer checks](../tools/test_body_transfer.py), chat and replay tests.
Each automatic attempt allows 24 actions and 32 virtual CPU instructions per
decision. The profile keeps up to 64 actions in a scene, the first rested
trial per load and 32 labels. On reload, Pi verifies the checksum and replays
the actions to recover its bounds. `Checkpoint Pi` and `Rollback Pi` include
this record along with the rest of a managed profile.
