@echo off
rem Pi's test suite -- no Rust. Run from anywhere: test.cmd
rem 1. Self-hosting: the seed compiles the compiler (g1), g1 compiles it again (g2), g2 once more (g3); g2 and g3
rem    must be byte-identical. g2 is the compiler under test. If g2 differs from the seed, the seed is stale
rem    (pic.pi changed): `build.cmd reseed` makes g2 the new seed once this suite passes.
rem 2. Every program in examples\native\golden\ is compiled by g2 and run, fed golden\<name>.in as its input if
rem    there is one (else no input); its output must match the golden file byte for byte.
rem 3. The agent's memory: two runs sharing a memory file.
rem The Linux compiler (seed\pic) is built from the same source: g2 cross-compiles it and says whether the one in
rem seed\ is current. test.sh is this suite on Linux, held to the same golden files.
rem Set PI_NO_GPU=1 on a machine without an NVIDIA GPU (CI does) to skip the one GPU golden program.
setlocal enabledelayedexpansion
cd /d "%~dp0"
if not exist out mkdir out
set fail=0
set n=0
call tools\bootstrap.cmd seed\pic.exe out\t_g1.exe || exit /b 1
call tools\bootstrap.cmd out\t_g1.exe out\t_g2.exe || exit /b 1
call tools\bootstrap.cmd out\t_g2.exe out\t_g3.exe || exit /b 1
fc /b out\t_g2.exe out\t_g3.exe >nul
if errorlevel 1 (echo FAIL fixpoint: the compiler does not reproduce itself & set fail=1) else (echo ok   fixpoint: the compiler reproduces itself)
fc /b out\t_g2.exe seed\pic.exe >nul
if errorlevel 1 (echo note seed is stale: run build.cmd reseed once this passes) else (echo ok   seed is current)
call tools\bootstrap.cmd out\t_g2.exe out\t_gl linux || exit /b 1
fc /b out\t_gl seed\pic >nul
if errorlevel 1 (echo note the Linux seed is stale: run build.cmd reseed once this passes) else (echo ok   the Linux compiler built here is seed\pic)
python tools\test_bootstrap.py || exit /b 1
python tools\check_integration.py || exit /b 1
python tools\test_pi_calls.py out\t_g2.exe || exit /b 1
python tools\test_reasoning.py out\t_g2.exe || exit /b 1
python tools\test_experiment_unity.py out\t_g2.exe || exit /b 1
python tools\test_write_receipts.py out\t_g2.exe || exit /b 1
python tools\test_reach.py out\t_g2.exe || exit /b 1
python tools\test_transfer_studies.py out\t_g2.exe || exit /b 1
python tools\test_w3_score.py || exit /b 1
python tools\test_trace_transfer.py || exit /b 1
for %%f in (examples\native\golden\*.out) do (
  set p=%%~nf
  set skip=0
  if defined PI_NO_GPU if /i "!p!"=="gpuforms" set skip=1
  if !skip!==1 (
    echo skip !p!: needs an NVIDIA GPU
  ) else (
  set /a n+=1
  if exist out\t_!p!.exe del out\t_!p!.exe
  out\t_g2.exe examples\native\!p!.pi out\t_!p!.exe >nul
  if not exist out\t_!p!.exe (
    echo FAIL !p!: did not compile
    set fail=1
  ) else (
    python tools\run_golden.py !p! > out\t_!p!.txt
    if errorlevel 1 (
      echo FAIL !p!: execution failed
      set fail=1
    ) else (
      fc /b out\t_!p!.txt %%f >nul
      if errorlevel 1 (echo FAIL !p!: output differs from golden & set fail=1) else (echo ok   !p!)
    )
  )
  )
)
rem 3. The agent remembers across runs: teach it with a memory file, start it afresh, ask; the answers must match.
if exist out\t_agent.exe (
  if exist out\t_mem.txt del out\t_mem.txt
  out\t_agent.exe out\t_mem.txt < examples\native\golden\agent_teach.in > nul
  out\t_agent.exe out\t_mem.txt < examples\native\golden\agent_recall.in > out\t_recall.txt
  fc /b out\t_recall.txt examples\native\golden\agent_recall.expect >nul
  if errorlevel 1 (echo FAIL agent memory: it did not remember across runs & set fail=1) else (echo ok   agent remembers across runs)
)
rem Verify teaching, correction and transfer in separate processes.
if exist out\t_heed.exe (
  if exist out\t_heed.lessons del out\t_heed.lessons
  (
    out\t_heed.exe memory out\t_heed.lessons teach "sum of ravels" 2,3 10
    out\t_heed.exe memory out\t_heed.lessons teach "product of ravels" 2,3 24
    out\t_heed.exe memory out\t_heed.lessons use "product of ravels" 3,5,7
    out\t_heed.exe memory out\t_heed.lessons use "count ravels" 3,5,7
    out\t_heed.exe memory out\t_heed.lessons teach "product of ravels" 2,3 12
    out\t_heed.exe memory out\t_heed.lessons use "product of ravels" 3,5,7
    out\t_heed.exe memory out\t_heed.lessons teach "sum of twill" 2,3 13
    out\t_heed.exe memory out\t_heed.lessons teach "sum of twill" 3,4 25
    out\t_heed.exe memory out\t_heed.lessons use "product of twill" 2,3,4
    out\t_heed.exe memory out\t_heed.lessons teach "sum of cubes" 2 8
    out\t_heed.exe memory out\t_heed.lessons teach "sum of cubes" 3 27
    out\t_heed.exe memory out\t_heed.lessons teach "sum of cubes" 4 64
    out\t_heed.exe memory out\t_heed.lessons teach "sum of cubes" 2,3 35
    out\t_heed.exe memory out\t_heed.lessons use "sum of cubes" 4,5
  ) > out\t_heed_memory.txt
  fc /b out\t_heed_memory.txt examples\native\golden\heed_memory.expect >nul
  if errorlevel 1 (echo FAIL Heed lesson memory & set fail=1) else (echo ok   Heed transfers corrections across runs)
)
python tools\test_representation.py out\t_representation.exe || exit /b 1
python tools\test_legacy_words.py out\t_learn.exe out\t_listlearn.exe || exit /b 1
rem Simulated body, motor controller and transfer to new loads.
for %%b in (bodyworldcheck bodymotorcheck bodycheck bodyadaptcheck bodyworkcheck bodytimingcheck bodyfatiguecheck sensecheck episodecheck workcheck stationcheck objectcheck trustcheck guestcheck) do (
  out\t_g2.exe examples\native\%%b.pi out\%%b.exe >nul
  if errorlevel 1 set fail=1
)
python tools\test_bodyworld.py out\bodyworldcheck.exe
if errorlevel 1 set fail=1
python tools\test_bodymotor.py out\bodymotorcheck.exe
if errorlevel 1 set fail=1
python tools\test_body_transfer.py out\bodycheck.exe
if errorlevel 1 set fail=1
python tools\test_body_adapt.py out\bodyadaptcheck.exe
if errorlevel 1 set fail=1
python tools\test_body_work.py out\bodyworkcheck.exe
if errorlevel 1 set fail=1
python tools\test_body_timing.py out\bodytimingcheck.exe out\bodyadaptcheck.exe
if errorlevel 1 set fail=1
python tools\test_body_shift_timing.py out\bodytimingcheck.exe out\bodyadaptcheck.exe
if errorlevel 1 set fail=1
python tools\test_body_fatigue.py out\bodyfatiguecheck.exe
if errorlevel 1 set fail=1
python tools\test_sense_learning.py out\sensecheck.exe
if errorlevel 1 set fail=1
python tools\test_sense_transfer.py out\sensecheck.exe
if errorlevel 1 set fail=1
python tools\test_sense_stress.py out\sensecheck.exe
if errorlevel 1 set fail=1
python tools\test_episode_transfer.py out\episodecheck.exe
if errorlevel 1 set fail=1
python tools\test_work_policy.py out\workcheck.exe
if errorlevel 1 set fail=1
python tools\test_trust_transfer.py out\trustcheck.exe
if errorlevel 1 set fail=1
python tools\test_guest_execution.py out\guestcheck.exe out\t_g2.exe
if errorlevel 1 set fail=1
python tools\test_object_transfer.py out\objectcheck.exe
if errorlevel 1 set fail=1
python tools\test_station_transfer.py out\stationcheck.exe
if errorlevel 1 set fail=1
rem Native checkpoint continuation and coordinated profile recovery on Windows.
out\t_g2.exe examples\native\chat.pi out\checkpoint-chat.exe >nul
if errorlevel 1 (set fail=1) else (
  python tools\test_episode_chat.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_work_chat.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_route_tongue.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_station_chat.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_object_chat.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_trust_chat.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_trust_history.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_search_energy.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_action_meanings.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_chip_capacity.py out\t_g2.exe out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_walk_energy.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_walk_budget.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_walk_study.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_grounded_chat.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_terrain_chat.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_terrain_replay.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_terrain_study.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  out\t_g2.exe examples\native\self.pi out\profile-self.exe >nul
  if errorlevel 1 (set fail=1) else (
    python tools\test_situated.py out\checkpoint-chat.exe out\profile-self.exe
    if errorlevel 1 set fail=1
    python tools\test_word_merge.py out\t_g2.exe
    if errorlevel 1 set fail=1
    python tools\test_word_exchange.py out\t_mind.exe out\t_mindsvc.exe out\checkpoint-chat.exe
    if errorlevel 1 set fail=1
    if exist out\profile-ask.exe del out\profile-ask.exe
    out\t_g2.exe examples\native\ask.pi out\profile-ask.exe >nul
    if not exist out\profile-ask.exe exit /b 1
    python tools\test_transfer_roles.py out\checkpoint-chat.exe out\profile-ask.exe out\profile-self.exe
    if errorlevel 1 set fail=1
    python tools\test_predictions.py out\checkpoint-chat.exe out\profile-ask.exe out\profile-self.exe
    if errorlevel 1 set fail=1
    python tools\test_decision_consistency.py out\checkpoint-chat.exe out\profile-ask.exe out\profile-self.exe
    if errorlevel 1 set fail=1
    python tools\test_profile_unity.py out\checkpoint-chat.exe out\profile-self.exe out\t_mind.exe out\t_mindsvc.exe --ask out\profile-ask.exe
    if errorlevel 1 set fail=1
    python tools\test_sw_lifetime.py out\checkpoint-chat.exe out\profile-self.exe out\t_mind.exe out\t_mindsvc.exe
    if errorlevel 1 set fail=1
    python tools\test_sw_cognition.py out\t_g2.exe out\checkpoint-chat.exe
    if errorlevel 1 set fail=1
    python tools\test_sw_mind.py out\t_g2.exe out\t_mind.exe out\t_mindsvc.exe
    if errorlevel 1 set fail=1
    python tools\test_sw_world.py out\t_g2.exe
    if errorlevel 1 set fail=1
    python tools\test_sw_body.py out\t_g2.exe
    if errorlevel 1 set fail=1
    python tools\test_word_transfer.py out\checkpoint-chat.exe out\profile-self.exe
    if errorlevel 1 set fail=1
  )
  python tools\test_study_transfer.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  out\t_g2.exe examples\native\discoverynight.pi out\discoverynight.exe >nul
  if errorlevel 1 (set fail=1) else (
    python tools\test_discovery_night.py out\checkpoint-chat.exe out\discoverynight.exe
    if errorlevel 1 set fail=1
    python tools\test_study_night.py out\checkpoint-chat.exe out\discoverynight.exe out\t_g2.exe
    if errorlevel 1 set fail=1
  )
  python tools\test_grounded_tasks.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_shared_tasks.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_object_language.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_station_predict.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_sense_chat.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_body_chat.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_body_adapt_chat.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_body_watch.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_body_replay.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_cognition.py out\checkpoint-chat.exe -k curiosity -k future -k action_cost -k bench_rejects -k pair_replay -k cognition_record
  if errorlevel 1 set fail=1
  python tools\test_neuron_evolution.py out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  python tools\test_job_cache.py out\t_g2.exe out\checkpoint-chat.exe
  if errorlevel 1 set fail=1
  out\t_g2.exe examples\native\improve.pi out\improve-test.exe >nul
  if errorlevel 1 (set fail=1) else (
    python tools\test_improve.py out\improve-test.exe out\checkpoint-chat.exe out\t_g2.exe
    if errorlevel 1 set fail=1
  )
  out\t_g2.exe examples\native\procedurecheck.pi out\procedurecheck.exe >nul
  if errorlevel 1 (set fail=1) else (
    python tools\test_learning_procedures.py out\checkpoint-chat.exe out\procedurecheck.exe
    if errorlevel 1 set fail=1
    python tools\test_cost_research.py out\checkpoint-chat.exe out\procedurecheck.exe
    if errorlevel 1 set fail=1
    python tools\test_generations.py out\checkpoint-chat.exe out\procedurecheck.exe
    if errorlevel 1 set fail=1
    python tools\test_grids.py out\checkpoint-chat.exe out\procedurecheck.exe
    if errorlevel 1 set fail=1
    python tools\test_grid_plans.py out\checkpoint-chat.exe out\procedurecheck.exe
    if errorlevel 1 set fail=1
    python tools\test_grid_memory.py out\checkpoint-chat.exe
    if errorlevel 1 set fail=1
    python tools\test_rotas.py out\checkpoint-chat.exe
    if errorlevel 1 set fail=1
    python tools\test_methods.py out\checkpoint-chat.exe out\procedurecheck.exe
    if errorlevel 1 set fail=1
    python tools\benchmark_methods.py out\checkpoint-chat.exe --rounds 1 --seed 1836914662
    if errorlevel 1 set fail=1
    out\t_g2.exe examples\native\deploycheck.pi out\deploycheck.exe >nul
    if errorlevel 1 (set fail=1) else (
      python tools\test_deployment.py out\deploycheck.exe
      if errorlevel 1 set fail=1
    )
    python tools\test_answer_memory.py out\checkpoint-chat.exe
    if errorlevel 1 set fail=1
    python tools\test_centered.py out\checkpoint-chat.exe out\procedurecheck.exe
    if errorlevel 1 set fail=1
    python tools\test_calibration.py out\checkpoint-chat.exe out\procedurecheck.exe
    if errorlevel 1 set fail=1
    out\t_g2.exe examples\native\probecheck.pi out\probecheck.exe >nul
    if errorlevel 1 (set fail=1) else (
      python tools\test_probes.py out\checkpoint-chat.exe out\probecheck.exe
      if errorlevel 1 set fail=1
      python tools\test_probe_games.py out\checkpoint-chat.exe
      if errorlevel 1 set fail=1
      python tools\test_probe_trials.py out\checkpoint-chat.exe out\probecheck.exe
      if errorlevel 1 set fail=1
      out\t_g2.exe examples\native\swprobecheck.pi out\swprobecheck.exe >nul
      if errorlevel 1 (set fail=1) else (
        python tools\test_swprobe.py out\swprobecheck.exe
        if errorlevel 1 set fail=1
      )
      out\t_g2.exe examples\native\swimagecheck.pi out\swimagecheck.exe >nul
      if errorlevel 1 (set fail=1) else (
        python tools\test_softwell_images.py out\swimagecheck.exe
        if errorlevel 1 set fail=1
      )
      python tools\test_softwell_archive.py
      if errorlevel 1 set fail=1
      python tools\test_softwell_tuning.py out\checkpoint-chat.exe out\probecheck.exe
      if errorlevel 1 set fail=1
      python tools\test_softwell_batch.py out\checkpoint-chat.exe out\probecheck.exe
      if errorlevel 1 set fail=1
      python tools\test_softwell_pool.py out\checkpoint-chat.exe out\probecheck.exe
      if errorlevel 1 set fail=1
      python tools\test_softwell_schedule.py
      if errorlevel 1 set fail=1
      python tools\test_softwell_transfer.py out\checkpoint-chat.exe out\probecheck.exe
      if errorlevel 1 set fail=1
    )
    python tools\benchmark_calibration.py out\checkpoint-chat.exe --demo >nul
    if errorlevel 1 set fail=1
    python tools\benchmark_calibration.py out\checkpoint-chat.exe --rounds 2 --seed 1836914662
    if errorlevel 1 set fail=1
    python tools\test_joint_rotas.py out\checkpoint-chat.exe
    if errorlevel 1 set fail=1
    python tools\test_rota_goals.py out\checkpoint-chat.exe
    if errorlevel 1 set fail=1
    python tools\benchmark_autonomy.py out\checkpoint-chat.exe --rounds 2 --seed 1836914662
    if errorlevel 1 set fail=1
  )
  python tools\test_model_word.py out\t_g2.exe out\checkpoint-chat.exe out\t_mind.exe
  if errorlevel 1 set fail=1
  out\t_g2.exe examples\native\memorycheck.pi out\memorycheck.exe >nul
  if errorlevel 1 (set fail=1) else (
    python tools\test_mind_memory.py out\memorycheck.exe out\checkpoint-chat.exe out\t_mind.exe out\t_mindsvc.exe
    if errorlevel 1 set fail=1
  )
  out\t_g2.exe examples\native\checkpointcheck.pi out\checkpointcheck.exe >nul
  if errorlevel 1 (set fail=1) else (
    python tools\test_profile_checkpoint.py out\checkpointcheck.exe out\checkpoint-chat.exe
    if errorlevel 1 set fail=1
  )
)
if !fail!==0 (echo ALL PASS: fixpoint and !n! programs & exit /b 0)
echo SOME FAILED
exit /b 1
