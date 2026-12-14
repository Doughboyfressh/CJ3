#!/bin/sh
# The Linux suite: what test.cmd checks on Windows, with the Linux compiler (seed/pic).
#   1. The self-compile fixpoint: the seed builds the compiler, which builds itself, which builds itself again;
#      the last two must be the same file, byte for byte.
#   2. Cross-compile the Windows compiler and report whether both checked-in seeds are current.
#   3. Every program with a golden file is compiled, run, and its output compared byte for byte -- the same golden
#      files Windows is held to. gpu for runs on the software chip, so it is not skipped. Programs that still
#      need a Windows-only facility are listed in WINDOWS_ONLY and skipped. Step 3 runs 4 programs at a time
#      (xargs -P 4, worker mode __worker below); each worker writes one result line to out/par/<program>.result,
#      and the results are reported in golden-file order, so the output is identical to the sequential loop.
#   4. The agent remembers across runs.
cd "$(dirname "$0")" || exit 1
mkdir -p out out/par

# One golden program, run by a worker: compile it with out/t_g2, run it, and
# compare its output with the golden file — exactly what the sequential loop
# did, except the verdict goes to out/par/<program>.result (one line) and any
# compiler/run diagnostics go to out/par/<program>.{compile,run}.log, so four
# workers can run at once without interleaving their output. The result is
# published by renaming a temp file into place, so the aggregation below never
# sees a half-written line. Invoked as: sh "$0" __worker <program>.
run_one() {
  p=$1
  mkdir -p out/par
  rm -f "out/t_$p"
  out/t_g2 "examples/native/$p.pi" "out/t_$p" > /dev/null 2> "out/par/$p.compile.log"
  if [ ! -x "out/t_$p" ]; then
    echo "FAIL $p: did not compile" > "out/par/$p.result.tmp"
    mv "out/par/$p.result.tmp" "out/par/$p.result"
    return 1
  fi
  if ! python3 tools/run_golden.py "$p" > "out/t_$p.txt" 2> "out/par/$p.run.log"; then
    echo "FAIL $p: execution failed" > "out/par/$p.result.tmp"
  elif cmp -s "out/t_$p.txt" "examples/native/golden/$p.out"; then
    echo "ok   $p" > "out/par/$p.result.tmp"
  else
    echo "FAIL $p: output differs from golden" > "out/par/$p.result.tmp"
  fi
  mv "out/par/$p.result.tmp" "out/par/$p.result"
  case "$(cat "out/par/$p.result")" in FAIL*) return 1;; esac
  return 0
}

if [ "$1" = "__worker" ]; then
  run_one "$2"
  exit $?
fi
WINDOWS_ONLY=""
fail=0
n=0
bootstrap() {
  if ! rm -f "$2" || ! "$1" examples/pic.pi "$2" ${3:+"$3"} > /dev/null ||
     [ ! -s "$2" ] || { [ "$3" != windows ] && [ ! -x "$2" ]; }; then
    echo "FAIL $1 could not build $2"
    exit 1
  fi
}
bootstrap seed/pic out/t_g0
bootstrap out/t_g0 out/t_g1
bootstrap out/t_g1 out/t_g2
if cmp -s out/t_g1 out/t_g2; then echo "ok   fixpoint"; else echo "FAIL fixpoint: the compiler does not reproduce itself"; fail=1; fi
if cmp -s out/t_g2 seed/pic; then echo "ok   seed is current"; else echo "note seed is stale: run ./build.sh reseed once this passes"; fi
bootstrap out/t_g2 out/t_gw.exe windows
if cmp -s out/t_gw.exe seed/pic.exe; then echo "ok   the Windows compiler built here is seed/pic.exe"; else echo "note seed/pic.exe is not what this source builds: run ./build.sh reseed"; fi
python3 tools/test_bootstrap.py || exit 1
python3 tools/check_integration.py || exit 1
python3 tools/test_pi_calls.py out/t_g2 || exit 1
python3 tools/test_reasoning.py out/t_g2 || exit 1
python3 tools/test_experiment_unity.py out/t_g2 || exit 1
python3 tools/test_write_receipts.py out/t_g2 || exit 1
python3 tools/test_reach.py out/t_g2 || exit 1
python3 tools/test_transfer_studies.py out/t_g2 || exit 1
python3 tools/test_w3_score.py || exit 1
python3 tools/test_trace_transfer.py || exit 1
# The golden loop, 4 at a time. mind runs first: it is the long pole (a full
# life, ~13 min) and starting it first hides its latency under the rest of
# the programs. Results are reported below in golden-file order, exactly as
# the sequential loop did, so the output is unchanged. xargs -P 4 is a true
# work queue (a slot is reused as soon as a program finishes), which matters
# because mind would stall a batch barrier for its whole runtime.
rm -f out/par/*.result out/par/*.log
: > out/par/launch.txt
for f in examples/native/golden/*.out; do
  p=$(basename "$f" .out)
  case " $WINDOWS_ONLY " in *" $p "*) continue;; esac
  [ "$p" = "mind" ] && echo "$p" >> out/par/launch.txt
done
for f in examples/native/golden/*.out; do
  p=$(basename "$f" .out)
  case " $WINDOWS_ONLY " in *" $p "*) continue;; esac
  [ "$p" = "mind" ] && continue
  echo "$p" >> out/par/launch.txt
done
xargs -P 4 -r -n 1 sh "$0" __worker < out/par/launch.txt || true
for f in examples/native/golden/*.out; do
  p=$(basename "$f" .out)
  case " $WINDOWS_ONLY " in *" $p "*) echo "skip $p: needs a Windows-only facility"; continue;; esac
  n=$((n + 1))
  if [ -s "out/par/$p.result" ]; then
    [ -s "out/par/$p.compile.log" ] && cat "out/par/$p.compile.log" >&2
    [ -s "out/par/$p.run.log" ] && cat "out/par/$p.run.log" >&2
    cat "out/par/$p.result"
    case "$(cat "out/par/$p.result")" in FAIL*) fail=1;; esac
  else
    echo "FAIL $p: no result (worker did not finish)"
    fail=1
  fi
done
if [ -x out/t_agent ]; then
  rm -f out/t_mem.txt
  out/t_agent out/t_mem.txt < examples/native/golden/agent_teach.in > /dev/null
  out/t_agent out/t_mem.txt < examples/native/golden/agent_recall.in > out/t_recall.txt
  if cmp -s out/t_recall.txt examples/native/golden/agent_recall.expect; then echo "ok   agent remembers across runs"; else echo "FAIL agent memory: it did not remember across runs"; fail=1; fi
fi
# Each invocation starts a new process; the lesson file is their only shared state.
if [ -x out/t_heed ]; then
  rm -f out/t_heed.lessons
  {
    out/t_heed memory out/t_heed.lessons teach "sum of ravels" 2,3 10
    out/t_heed memory out/t_heed.lessons teach "product of ravels" 2,3 24
    out/t_heed memory out/t_heed.lessons use "product of ravels" 3,5,7
    out/t_heed memory out/t_heed.lessons use "count ravels" 3,5,7
    out/t_heed memory out/t_heed.lessons teach "product of ravels" 2,3 12
    out/t_heed memory out/t_heed.lessons use "product of ravels" 3,5,7
    out/t_heed memory out/t_heed.lessons teach "sum of twill" 2,3 13
    out/t_heed memory out/t_heed.lessons teach "sum of twill" 3,4 25
    out/t_heed memory out/t_heed.lessons use "product of twill" 2,3,4
    out/t_heed memory out/t_heed.lessons teach "sum of cubes" 2 8
    out/t_heed memory out/t_heed.lessons teach "sum of cubes" 3 27
    out/t_heed memory out/t_heed.lessons teach "sum of cubes" 4 64
    out/t_heed memory out/t_heed.lessons teach "sum of cubes" 2,3 35
    out/t_heed memory out/t_heed.lessons use "sum of cubes" 4,5
  } > out/t_heed_memory.txt
  if cmp -s out/t_heed_memory.txt examples/native/golden/heed_memory.expect; then echo "ok   Heed transfers corrections across runs"; else echo "FAIL Heed lesson memory"; fail=1; fi
fi
python3 tools/test_legacy_words.py "$PWD/out/t_learn" "$PWD/out/t_listlearn" || exit 1
# Exercise both native dialogue entry points with an isolated profile.
(
  set -e
  profile=$(mktemp -d)
  trap 'rm -rf "$profile"' EXIT
  mkdir "$profile/out"
  root=$PWD
  out/t_g2 examples/native/chat.pi "$profile/chat" >/dev/null
  python3 tools/test_job_cache.py out/t_g2 "$profile/chat"
  out/t_g2 examples/native/improve.pi "$profile/improve" >/dev/null
  python3 tools/test_improve.py "$profile/improve" "$profile/chat" out/t_g2
  out/t_g2 examples/native/ask.pi "$profile/ask" >/dev/null
  python3 tools/test_neuron_evolution.py "$profile/chat"
  python3 tools/test_cognition.py "$profile/chat"
  out/t_g2 examples/native/procedurecheck.pi "$profile/procedurecheck" >/dev/null
  python3 tools/test_learning_procedures.py "$profile/chat" "$profile/procedurecheck"
  python3 tools/test_cost_research.py "$profile/chat" "$profile/procedurecheck"
  python3 tools/test_generations.py "$profile/chat" "$profile/procedurecheck"
  python3 tools/test_grids.py "$profile/chat" "$profile/procedurecheck"
  python3 tools/test_grid_plans.py "$profile/chat" "$profile/procedurecheck"
  python3 tools/test_grid_memory.py "$profile/chat"
  python3 tools/test_rotas.py "$profile/chat"
  python3 tools/test_methods.py "$profile/chat" "$profile/procedurecheck"
  python3 tools/benchmark_methods.py "$profile/chat" --rounds 1 --seed 1836914662
  out/t_g2 examples/native/deploycheck.pi "$profile/deploycheck" >/dev/null
  python3 tools/test_deployment.py "$profile/deploycheck"
  python3 tools/test_answer_memory.py "$profile/chat"
  python3 tools/test_centered.py "$profile/chat" "$profile/procedurecheck"
  python3 tools/test_calibration.py "$profile/chat" "$profile/procedurecheck"
  out/t_g2 examples/native/probecheck.pi "$profile/probecheck" >/dev/null
  python3 tools/test_probes.py "$profile/chat" "$profile/probecheck"
  python3 tools/test_probe_games.py "$profile/chat"
  python3 tools/test_probe_trials.py "$profile/chat" "$profile/probecheck"
  out/t_g2 examples/native/swprobecheck.pi "$profile/swprobecheck" >/dev/null
  out/t_g2 examples/native/swimagecheck.pi "$profile/swimagecheck" >/dev/null
  python3 tools/test_swprobe.py "$profile/swprobecheck"
  python3 tools/test_softwell_images.py "$profile/swimagecheck"
  python3 tools/test_softwell_archive.py
  python3 tools/test_softwell_tuning.py "$profile/chat" "$profile/probecheck"
  python3 tools/test_softwell_batch.py "$profile/chat" "$profile/probecheck"
  python3 tools/test_softwell_pool.py "$profile/chat" "$profile/probecheck"
  python3 tools/test_softwell_schedule.py
  python3 tools/test_softwell_transfer.py "$profile/chat" "$profile/probecheck"
  for program in bodyworldcheck bodymotorcheck bodycheck bodyadaptcheck bodyworkcheck bodytimingcheck bodyfatiguecheck sensecheck episodecheck workcheck stationcheck objectcheck trustcheck guestcheck; do
    out/t_g2 "examples/native/$program.pi" "$profile/$program" >/dev/null
  done
  python3 tools/test_bodyworld.py "$profile/bodyworldcheck"
  python3 tools/test_bodymotor.py "$profile/bodymotorcheck"
  python3 tools/test_body_transfer.py "$profile/bodycheck"
  python3 tools/test_body_adapt.py "$profile/bodyadaptcheck"
  python3 tools/test_body_work.py "$profile/bodyworkcheck"
  python3 tools/test_body_chat.py "$profile/chat"
  python3 tools/test_body_adapt_chat.py "$profile/chat"
  python3 tools/test_body_timing.py "$profile/bodytimingcheck" "$profile/bodyadaptcheck"
  python3 tools/test_body_shift_timing.py "$profile/bodytimingcheck" "$profile/bodyadaptcheck"
  python3 tools/test_body_fatigue.py "$profile/bodyfatiguecheck"
  python3 tools/test_sense_learning.py "$profile/sensecheck"
  python3 tools/test_sense_transfer.py "$profile/sensecheck"
  python3 tools/test_sense_stress.py "$profile/sensecheck"
  python3 tools/test_sense_chat.py "$profile/chat"
  python3 tools/test_episode_transfer.py "$profile/episodecheck"
  python3 tools/test_episode_chat.py "$profile/chat"
  python3 tools/test_work_policy.py "$profile/workcheck"
  python3 tools/test_work_chat.py "$profile/chat"
  python3 tools/test_route_tongue.py "$profile/chat"
  python3 tools/test_station_transfer.py "$profile/stationcheck"
  python3 tools/test_station_chat.py "$profile/chat"
  python3 tools/test_station_predict.py "$profile/chat"
  python3 tools/test_object_transfer.py "$profile/objectcheck"
  python3 tools/test_object_chat.py "$profile/chat"
  python3 tools/test_object_language.py "$profile/chat"
  python3 tools/test_trust_transfer.py "$profile/trustcheck"
  python3 tools/test_guest_execution.py "$profile/guestcheck" out/t_g2
  python3 tools/test_trust_chat.py "$profile/chat"
  python3 tools/test_trust_history.py "$profile/chat"
  python3 tools/test_search_energy.py "$profile/chat"
  python3 tools/test_action_meanings.py "$profile/chat"
  python3 tools/test_chip_capacity.py out/t_g2 "$profile/chat"
  python3 tools/test_walk_energy.py "$profile/chat"
  python3 tools/test_walk_budget.py "$profile/chat"
  python3 tools/test_walk_study.py "$profile/chat"
  python3 tools/test_grounded_chat.py "$profile/chat"
  python3 tools/test_terrain_chat.py "$profile/chat"
  python3 tools/test_terrain_replay.py "$profile/chat"
  python3 tools/test_terrain_study.py "$profile/chat"
  out/t_g2 examples/native/self.pi "$profile/self" >/dev/null
  python3 tools/test_situated.py "$profile/chat" "$profile/self"
  python3 tools/test_word_merge.py out/t_g2
  python3 tools/test_word_exchange.py "$root/out/t_mind" "$root/out/t_mindsvc" "$profile/chat"
  python3 tools/test_transfer_roles.py "$profile/chat" "$profile/ask" "$profile/self"
  python3 tools/test_predictions.py "$profile/chat" "$profile/ask" "$profile/self"
  python3 tools/test_decision_consistency.py "$profile/chat" "$profile/ask" "$profile/self"
  python3 tools/test_profile_unity.py "$profile/chat" "$profile/self" "$root/out/t_mind" "$root/out/t_mindsvc" --ask "$profile/ask"
  python3 tools/test_sw_lifetime.py "$profile/chat" "$profile/self" "$root/out/t_mind" "$root/out/t_mindsvc"
  python3 tools/test_sw_cognition.py out/t_g2 "$profile/chat"
  python3 tools/test_sw_mind.py out/t_g2 "$root/out/t_mind" "$root/out/t_mindsvc"
  python3 tools/test_sw_world.py out/t_g2
  python3 tools/test_sw_body.py out/t_g2
  python3 tools/test_word_transfer.py "$profile/chat" "$profile/self"
  python3 tools/test_study_transfer.py "$profile/chat"
  python3 tools/test_grounded_tasks.py "$profile/chat"
  python3 tools/test_shared_tasks.py "$profile/chat"
  python3 tools/test_body_watch.py "$profile/chat"
  python3 tools/test_body_replay.py "$profile/chat"
  python3 tools/benchmark_calibration.py "$profile/chat" --demo >/dev/null
  python3 tools/benchmark_calibration.py "$profile/chat" --rounds 2 --seed 1836914662
  python3 tools/test_joint_rotas.py "$profile/chat"
  python3 tools/test_rota_goals.py "$profile/chat"
  python3 tools/benchmark_autonomy.py "$profile/chat" --rounds 2 --seed 1836914662
  out/t_g2 examples/native/discoverynight.pi "$profile/discoverynight" >/dev/null
  python3 tools/test_discovery_night.py "$profile/chat" "$profile/discoverynight"
  python3 tools/test_study_night.py "$profile/chat" "$profile/discoverynight" out/t_g2
  out/t_g2 examples/native/memorycheck.pi "$profile/memorycheck" >/dev/null
  python3 tools/test_model_word.py out/t_g2 "$profile/chat" "$root/out/t_mind"
  python3 tools/test_mind_memory.py "$profile/memorycheck" "$profile/chat" "$root/out/t_mind" "$root/out/t_mindsvc"
  out/t_g2 examples/native/checkpointcheck.pi "$profile/checkpointcheck" >/dev/null
  python3 tools/test_profile_checkpoint.py "$profile/checkpointcheck" "$profile/chat"
  cd "$profile"
  ./chat < "$root/examples/native/golden/agent_teach.in" >/dev/null
  ./chat < "$root/examples/native/golden/agent_recall.in" > recall.txt
  cmp recall.txt "$root/examples/native/golden/agent_recall.expect"
  [ "$(./ask "Who is Ann's grandparent?")" = "Tom is Ann's grandparent." ]
  [ "$(./chat --remember violet)" = "saved (1 notes)" ]
  [ "$(./chat --recall violet)" = "violet" ]
  printf '%s\n' 'The sum of nells for 2 and 3 is 10.' '24.' | ./chat > lesson.txt
  grep -Fx 'What is product of nells on 2,3?' lesson.txt
  grep -Fx 'Learned nells: (e * 2) before reduction.' lesson.txt
  printf '%s\n' "What's the product of nells for 2, 4, and 6?" | ./chat > answer.txt
  grep -Fx '384. I applied (e * 2) to each input, then took the product of 4,8,12.' answer.txt
  printf '%s\n' 'The product of vems for 0 is 0.' 'What is the product of vems for 4,5,6?' | ./chat >/dev/null
  # Simulate a partial journal append between processes.
  printf '\nWhat is sum of invalid' >> out/chat_questions.txt
  printf '%s\n' "Who is Ann's grandparent?" '-105' | ./chat > resumed.txt
  grep -Fx 'What is product of vems on 3,5,7?' resumed.txt
  grep -Fx "Tom is Ann's grandparent." resumed.txt
  grep -Fx -- '-120' resumed.txt
  [ "$(./chat </dev/null)" = "Goodbye. I know 6 facts." ]
  printf '%s\n' 'The sum of novs for 2 and 3 is 10.' | ./chat >/dev/null
  printf '%s\n' cancel | ./chat > cancelled.txt
  grep -Fx 'Question cancelled.' cancelled.txt
  [ "$(./chat </dev/null)" = "Goodbye. I know 6 facts." ]
  printf '%s\n' 'Navo maps grid 1,1/2,3 to 1,1/3,2.' | ./chat > spatial.txt
  grep -Fx 'Learned navo as gfliph(_).' spatial.txt
  "$root/out/t_heed" grid out/chat_lessons.txt teach zemi 1,1/2,3 1,2/1,3
  printf '%s\n' 'Apply navo, then zemi to grid 1,2,3/4,5,6.' 'Reverse the order.' | ./chat > sequence.txt
  grep -Fx '[[3, 6], [2, 5], [1, 4]]' sequence.txt
  grep -Fx '[[4, 1], [5, 2], [6, 3]]' sequence.txt
  [ "$(./chat memory out/chat_lessons.txt use 'product of nells' 2,4,6)" = "384" ]
  printf '%s\n' 'Navo maps list 2,1,3 to 3,2,1.' | ./chat > list-lesson.txt
  grep -Fx 'Learned navo as rev(sort(_)).' list-lesson.txt
  [ "$("$root/out/t_heed" order out/chat_lessons.txt use navo 4,9,1)" = "[9, 4, 1]" ]
  printf '%s\n' 'Apply navo to list 4,9,1.' 'Apply navo then reverse to 4,9,1.' 'Reverse the order.' 'Apply navo to 1,2/3,4.' | ./chat > shapes.txt
  printf '%s\n' '[9, 4, 1]' '[1, 4, 9]' '[9, 4, 1]' '[[2, 1], [4, 3]]' 'Goodbye. I know 6 facts.' > shapes.expect
  cmp shapes.expect shapes.txt
  ln -s "$root/examples" examples
  ln -s "$root/out/t_g2" out/pic
  printf '%s\n' 'investigate on your own' | ./chat > discovery.txt
  grep -Fx 'Saved (x * 2) after checking six reserved inputs.' discovery.txt
  [ "$(./ask 'use discovery on 7')" = '(x * 2) at 7 = 14' ]
  ./ask 'investigate on your own' > next-discovery.txt
  grep -Fx 'Saved ((x + 3))^2 after checking six reserved inputs.' next-discovery.txt
  printf '%s\n' 'events on' '0' '1 on' '1 on on' > light.obs
  printf '%s\n' 'Demo? ||| Juniper ||| local ||| Telescope log' > out/research.kb
  printf '%s\n' 'Remember that Juniper is a telescope.' 'Teach language dax => RED' 'Teach language dax twice => RED RED' 'Teach language lug => BLUE' 'Teach language lug twice => BLUE BLUE' 'Teach language zup => GREEN' | ./chat >/dev/null
  printf '%s\n' 'Recall my note about the telescope.' 'Interpret zup twice' 'Plan goal 1 | light.obs' 'Research Demo?' 'Run program tongue | mini' 'Run program ../missing' | ./chat > programs.txt
  grep -Fx 'Juniper is a telescope.' programs.txt
  grep -Fx 'GREEN GREEN' programs.txt
  grep -Fx 'plan on' programs.txt
  grep -Fx 'evidence: Telescope log' programs.txt
  grep -Fx '  new sentences: 10 of 10 read rightly' programs.txt
  grep -Fx "Unknown native program. Ask 'list programs' from the Pi checkout." programs.txt
  printf '%s\n' 'Pivot maps list 2,1,3 to 3,1,2.' 'Teach language bim => sort' 'Teach language zor => reverse' 'Teach language kef => pivot' 'Teach language bim again => sort then sort' 'Teach language zor again => reverse then reverse' | ./chat >/dev/null
  printf '%s\n' 'Kef again' 'Kef on 4,9,1' 'Kef again on 4,9,1' 'Which telescope is mine?' 'Demo?' "Who is Ann's grandparent?" 'Unrelatedxyz?' | ./chat > coordinated.txt
  printf '%s\n' 'pivot then pivot' '[1, 9, 4]' '[4, 9, 1]' 'Related notebook entries:' 'Juniper is a telescope.' 'Juniper' 'evidence: Telescope log' 'source: local' "Tom is Ann's grandparent." "I don't understand that yet." 'Goodbye. I know 6 facts.' > coordinated.expect
  cmp coordinated.expect coordinated.txt
  printf '%s\n' 'Plan goal 1 using events on' 'outcome 0' "Who is Ann's grandparent?" 'outcome 2' '1' '1' 'Plan goal 0' 'Cancel plan' 'outcome 1' | ./chat > planning.txt
  printf '%s\n' 'Starting from reset, what is the outcome before any events? Reply outcome 0 or outcome 1.' 'Starting from reset, what is the outcome after on? Reply outcome 0 or outcome 1.' "Tom is Ann's grandparent." 'Give outcome 0 or outcome 1.' 'Starting from reset, what is the outcome after on on? Reply outcome 0 or outcome 1.' 'plan on' 'plan' 'Plan cleared.' 'There is no pending planning observation.' 'Goodbye. I know 6 facts.' > planning.expect
  cmp planning.expect planning.txt
  printf '%s\n' 'For lamp A, starting from reset, what is the outcome before any events? ||| 0 ||| bench log ||| Lamp dark at reset' 'For lamp A, starting from reset, what is the outcome after on? ||| 1 ||| bench log ||| Lamp lit after on' 'For lamp A, starting from reset, what is the outcome after on on? ||| unknown ||| bench log ||| No reading' >> out/research.kb
  printf '%s\n' 'Plan goal 1 using events on' 'Research plan for lamp A' 'Research Demo?' 'Research plan for lamp B' 'Research For lamp A, starting from reset, what is the outcome after on?' 'Research plan' 'outcome 1' 'Research plan' | ./chat > research-plan.txt
  grep -Fx 'evidence: Lamp dark at reset' research-plan.txt
  grep -Fx 'This plan is already researching lamp A.' research-plan.txt
  grep -Fx 'evidence: Lamp lit after on' research-plan.txt
  grep -Fx 'Starting from reset, what is the outcome after on on? Reply outcome 0 or outcome 1.' research-plan.txt
  grep -Fx 'The plan still needs a sourced binary outcome.' research-plan.txt
  grep -Fx 'plan on' research-plan.txt
  grep -Fx 'There is no pending planning observation.' research-plan.txt
  printf '%s\n' 'For lamp A, starting from reset, what is the outcome after on on? ||| 1 ||| bench log ||| Lamp remained lit' >> out/research.kb
  printf '%s\n' "Who is Ann's grandparent?" 'Find a way to turn on studio lamp.' 'Why will that work?' | ./chat > bench-plan.txt
  grep -Fx "Tom is Ann's grandparent." bench-plan.txt
  grep -Fx 'evidence: Simulated reset, then dim and measured 0.' bench-plan.txt
  grep -Fx 'evidence: Simulated reset, then brighten and measured 1.' bench-plan.txt
  grep -Fx 'plan brighten' bench-plan.txt
  grep -Fx 'For studio lamp: At reset the recorded outcome was 0. The recorded outcome after brighten from reset was 1, which matches the goal.' bench-plan.txt
  printf '%s\n' 'Find a way to turn on lamp A.' | ./chat > auto-plan.txt
  grep -Fx 'source: bench log' auto-plan.txt
  grep -Fx 'evidence: Lamp remained lit' auto-plan.txt
  grep -Fx 'plan on' auto-plan.txt
  printf '%s\n' 'For lamp A, starting from reset, what is the outcome after on? ||| 0 ||| second log ||| Lamp stayed dark' >> out/research.kb
  printf '%s\n' 'Plan goal 1 for lamp A using events on' 'outcome 1' 'Find a way to turn on lamp B.' | ./chat > resumed-goal.txt
  grep -Fx 'Sources disagree: For lamp A, starting from reset, what is the outcome after on?' resumed-goal.txt
  grep -Fx 'plan on' resumed-goal.txt
  grep -Fx 'Starting from reset, what is the outcome before any events? Reply outcome 0 or outcome 1.' resumed-goal.txt
  printf '%s\n' 'Find a way to turn on lamp A.' 'What do you need?' 'outcome unknown' 'What do you need?' 'outcome 1' 'What do you need?' | ./chat > goal-request.txt
  [ "$(grep -Fxc 'For lamp A, starting from reset, what is the outcome after on?' goal-request.txt)" = 2 ]
  grep -Fx 'Give outcome 0 or outcome 1.' goal-request.txt
  grep -Fx 'plan on' goal-request.txt
  grep -Fx 'There is no pending goal observation.' goal-request.txt
  printf '%s\n' 'events flip' '0' '1 flip' '0 flip flip' > toggle.obs
  printf '%s\n' 'Find a way to turn on beacon C.' '0' '1' '1' "Who is Ann's grandparent?" 'Why will that action work?' 'Plan goal 1 | toggle.obs | flip flip' 'Why will that work?' 'Cancel plan' 'Explain the plan' | ./chat > plan-reasons.txt
  grep -Fx 'For beacon C: At reset the recorded outcome was 0. The recorded outcome after on from reset was 1, which matches the goal.' plan-reasons.txt
  grep -Fx 'After flip flip the recorded outcome was 0. The learned model predicts outcome 1 after flip flip flip from reset. That exact sequence has no recorded outcome.' plan-reasons.txt
  grep -Fx 'There is no current plan to explain.' plan-reasons.txt
  printf '%s\n' 'Plan goal 1 for relay G using events press' 'The sum of lums for 2 and 3 is 10.' 'What do you need?' '24' 'outcome 0' 'outcome 1' 'outcome 1' 'What is the product of lums for 1 and 7?' 'Why will that work?' 'Explain the plan' | ./chat > followups.txt
  [ "$(grep -Fxc 'What is product of lums on 2,3?' followups.txt)" = 2 ]
  grep -Fx 'For relay G, starting from reset, what is the outcome before any events?' followups.txt
  grep -Fx 'The learned rule (e * 2) maps 1,7 to 2,14. Their product is 28.' followups.txt
  grep -Fx 'For relay G: At reset the recorded outcome was 0. The recorded outcome after press from reset was 1, which matches the goal.' followups.txt
  printf '%s\n' 'Teach curve wave 8=0 0=0 2=3 6=-3 4=0' | ./chat > trained.txt
  grep -Fx '5 samples, 2 hidden ReLU neurons.' trained.txt
  printf '%s\n' 'Curve wave at 5' 'Curve wave at 8' 'Curve wave at 9' 'Teach curve wave 2=0 6=0' 'Teach curve wave 3=9 bad' 'Curve wave at 3' | ./chat > curves.txt
  printf '%s\n' '-3/2' '0' 'Outside the taught range.' '5 samples, 0 hidden ReLU neurons.' 'Use integer X=Y lessons between -100000000 and 100000000.' '0' 'Goodbye. I know 6 facts.' > curves.expect
  cmp curves.expect curves.txt
  printf '%s\n' 'Plan goal 1 using events press' '0' '0' | ./chat > baseline.txt
  grep -Fx 'Goal unreachable in learned model.' baseline.txt
  printf '%s\n' 'Teach curve ramp 0=0 4=4' 'Curve ramp at 2' 'Teach curve ramp 2=3' | ./chat >/dev/null
  printf '%s\n' 'Plan goal 1 using events press' '0' '0' '1' 'Neuron status' | ./chat > transfer.txt
  grep -Fx 'plan press press' transfer.txt
  grep -Fx 'Shared surprise estimate: 736/1024.' transfer.txt
  printf '%s\n' 'Plan goal 1 using events press' '0' '0' '0' 'Neuron status' 'Curve ramp at 3' | ./chat > constant.txt
  grep -Fx 'Goal unreachable in learned model.' constant.txt
  grep -Fx 'Shared surprise estimate: 552/1024.' constant.txt
  grep -Fx '7/2. Can you check it? Teach curve ramp 3=VALUE with the observed integer.' constant.txt
  ln -s "$root/tools" tools
  ln -s "$root/out/t_heed" out/heed
  printf '%s\n' 'repair task slow' 'repair task fast' 'repair task slow' 'repair task fast' | ./chat > calibration.txt
  printf '%s\n' 'repair task slow' 'repair task fast' | ./chat > recurring.txt
  grep -Fx 'library repair; checked under supplied bound; 32 target observations; 4 prior verified comparisons.' recurring.txt
  grep -Fx 'Paid diagnostic: c b -> 0' recurring.txt
  grep -Fx 'ordinary repair; checked under supplied bound; 54 target observations; 5 prior verified comparisons.' recurring.txt
  grep -Fx 'Paid diagnostic: c b -> 1' recurring.txt
  printf '%s\n' 'What is the product of nells for 2 and 3?' 'No, it should be twelve.' 'No, it should be 12.' 'What is the product of nells for 3,5,7?' | ./chat > corrected.txt
  grep -Fx 'Give a whole-number correction.' corrected.txt
  grep -Fx '210. I took the product first, then applied (e * 2).' corrected.txt
  printf '%s\n' 'What is the product of nells for 4 and 5?' "Who is Ann's grandparent?" 'The correct answer is 30.' | ./chat > grounded.txt
  grep -Fx '40. I took the product first, then applied (e * 2).' grounded.txt
  grep -Fx 'Which result? Give the word, inputs, and corrected answer.' grounded.txt
  ./chat memory lessons teach "sum of ravels" 2,3 10 >/dev/null
  "$root/out/t_heed" memory lessons teach "product of ravels" 2,3 24 >/dev/null
  [ "$(./chat memory lessons use "product of ravels" 3,5,7)" = "840" ]
  printf '%s\n' 'The studio lamp is dark. How can I light it?' "It's stuffy in here. Can you get the air moving?" 'Why will that work?' | ./chat > effect-plan.txt
  grep -Fx 'plan brighten' effect-plan.txt
  grep -Fx 'plan enable spin' effect-plan.txt
  grep -Fx 'For desk fan: At reset the recorded outcome was 0. The recorded outcome after enable spin from reset was 1, which matches the goal.' effect-plan.txt
  ./ask 'decision matrix | cost=2, time=1 | Bus=9,4 | Train=6,8' > decision.txt
  printf '%s\n' 'Bus: cost 2 x 9 + time 1 x 4 = 22/30' 'Train: cost 2 x 6 + time 1 x 8 = 20/30' 'Highest weighted score: Bus' > decision.expect
  cmp decision.expect decision.txt
  ./ask 'decision matrix | cost=1, time=1 | Bus=9,4 | Train=5,8' | grep -Fx 'Tied for highest weighted score: Bus, Train'
  [ "$(./ask 'decision matrix | cost=1, time=1 | Bus=9 | Train=5,8')" = 'Give one score per criterion for Bus.' ]
  printf '%s\n' 'I counted 12 seats in 3 vans' 'I counted 20 seats in 5 vans' 'I counted 36 seats in 9 vans' | ./chat > /dev/null
  printf '%s\n' 'About how many seats?' 'Assume 2 teams' 'Assume 3 vans per 1 teams' 'Why?' 'I counted 30 seats in 6 vans' | ./chat > estimates.txt
  grep -Fx 'Estimated 24 seats from the assumptions.' estimates.txt
  grep -Fx '6 vans x (4 seats / 1 vans) = 24 seats. Rate inferred from 3 distinct observed group sizes.' estimates.txt
  grep -Fx 'Recorded. These observations disagree with a constant rate.' estimates.txt
  grep -F 'I can derive teams, vans. Give a rate connecting one of these to seats.' estimates.txt
  ./ask 'Please make the ribbon flutter.' > calibrated.txt
  grep -Fx 'Matched channel 2 to ribbon across 32 simulated traces.' calibrated.txt
  grep -Fx 'plan power open' calibrated.txt
  ./ask 'Please make the ribbon flutter.' | grep -Fx 'Reused channel 2 for ribbon from the saved calibration.'
)
if [ "$?" = 0 ]; then echo "ok   native chat and ask share persistent facts"; else echo "FAIL native dialogue integration"; fail=1; fi
if python3 tools/test_representation.py out/t_representation; then
  echo "ok   representation selection and external evaluation"
else
  echo "FAIL representation selection and external evaluation"
  fail=1
fi
if [ "$fail" = 0 ]; then echo "ALL PASS: fixpoint and $n programs"; exit 0; fi
echo "SOME FAILED"
exit 1
