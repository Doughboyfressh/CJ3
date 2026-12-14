"""Check the call audit against executable Pi, including negative controls."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from pi_calls import Reader, trace
from check_integration import declarations, enforce_boundaries, observation_access, sources


ROOT = Path(__file__).resolve().parents[1]
COMPILER = (Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 and not sys.argv[1].startswith("-")
            else ROOT / "seed" / ("pic.exe" if sys.platform == "win32" else "pic"))

PROGRAM = """
skill wanted(x) -> Any { return x + 1 }
skill decoy(x) -> Any { return x - 100 }
skill unused(x) -> Any { return x - 1 }
skill forward(callback, x) -> Any { return callback(x) }
skill factory(k) -> Any {
  let dead = fn(x) => unused(x)
  return fn(x) => wanted(x) + k
}
skill read(tool, x) -> Any {
  let selected = tool["read"]
  return forward(selected, x)
}
skill another() -> Any { return forward(decoy, 40) }
skill main() -> Any {
  let tool = {"write": decoy, "read": factory(1)}
  return read(tool, 40)
}
"""


class CallbackPaths(unittest.TestCase):
    def test_new_source_directory_is_audited_without_reading_profiles_or_builds(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("studies/new/trial.pi", "out/cache/trial.pi", ".pi-profile/trial.pi",
                         ".pi-checkpoints/rollback/trial.pi", "studies/out/cache.pi"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"skill main() -> Any { return 42 }" if name.startswith("studies/new/") else b"\xff")
            try:
                (root / "link").symlink_to(root / ".pi-profile", target_is_directory=True)
            except OSError:
                pass  # Windows may disallow link creation.
            self.assertEqual(list(sources(root)), ["studies/new/trial.pi"])

    def test_a_standalone_reader_cannot_substitute_its_own_authority(self):
        errors = []
        files = {}
        files["studies/extra.pi"] = """
            skill evidence_resolve(state,data,pre) -> Any { return state }
            skill main() -> Any { return evidence_resolve({},null,null) }
        """
        declarations(files, errors)
        self.assertEqual(errors, [
            "studies/extra.pi: evidence_resolve must use the definition in src/pi/reasoning.pi"])

    def test_journal_literals_are_owned_even_in_an_unused_helper(self):
        for value in ('"demonstrations.txt"', "'cognition.txt'", '"demon" ++ "strations.txt"',
                      r'"out\/cognition.txt"', '"out/trial/../demonstrations.txt"'):
            with self.subTest(value=value):
                errors = []
                declarations({"studies/extra.pi": """
                    skill factory() -> Any {
                      let resolve = chat_data
                      let names = {"key": VALUE}
                      return fn() => resolve(names["key"])
                    }
                    skill main() -> Any { return 42 }
                """.replace("VALUE", value)}, errors)
                self.assertEqual(len(errors), 1)
                self.assertIn("belongs to", errors[0])
        errors = []
        declarations({"studies/private.pi": """
            # chat_data("demonstrations.txt")
            skill main() -> Any {
              do print("Example file: cognition.txt.")
              return [read_file("fixtures/cognition.txt"),read_file("out/trial/demonstrations.txt")]
            }
        """}, errors)
        self.assertEqual(errors, [])

    def test_journal_owner_names_are_reserved_in_standalone_programs(self):
        for name in ("observation_source", "discovery_source", "profile_path", "observation_path",
                     "observation_commit", "observation_save", "cog_save", "pair_remember", "cog_turn"):
            with self.subTest(name=name):
                errors = []
                declarations({"studies/new.pi": f"skill {name}() -> Any {{ return null }}"}, errors)
                self.assertEqual(len(errors), 1)
                self.assertIn(f"{name} must use the definition", errors[0])

    def test_compiler_rule_cannot_be_removed_duplicated_or_relaxed(self):
        path = "src/pi/cognition.pi"
        original = (ROOT / path).read_text(encoding="utf-8")
        rule = re.search(r"reach\s*\{\s*direct\s+cog_save\s+from\s+([^}]*)}", original)
        self.assertIsNotNone(rule)
        owners = rule[1].split()

        def directive(names):
            return "reach { direct cog_save from " + " ".join(names) + " }"

        # The production declaration spans lines. Ordering and comments
        # are irrelevant, but every owner must appear exactly once.
        for valid in (rule[0], directive(reversed(owners)).replace("from ", "from # owners\n")):
            errors = []
            declarations({path: original.replace(rule[0], valid)}, errors)
            self.assertEqual(errors, [])
        for replacement, expected in (
            ("", "missing"),
            ("# " + directive(owners), "missing"),
            ("skill example() -> Any { return '" + directive(owners) + "' }", "missing"),
            (rule[0] + "\n" + rule[0], "duplicate"),
            (directive([*owners, "other"]), "exactly"),
            (directive(owners[:-1]), "exactly"),
            (directive([*owners, owners[0]]), "exactly"),
            (directive([*owners[:-1], "other"]), "exactly"),
            (directive(owners).replace("from ", "by "), "exactly"),
        ):
            with self.subTest(replacement=replacement):
                errors = []
                declarations({path: original.replace(rule[0], replacement)}, errors)
                self.assertEqual(len(errors), 1)
                self.assertIn("reach direct cog_save", errors[0])
                self.assertIn(expected, errors[0])

    def test_only_the_defining_module_can_supply_the_fixture_rule(self):
        path = "src/pi/observations.pi"
        original = (ROOT / path).read_text(encoding="utf-8")
        rule = re.search(r"reach\s*\{\s*direct\s+observation_fixture\b[^}]*}", original)
        self.assertIsNotNone(rule)
        errors = []
        declarations({path: original.replace(rule[0], ""), "studies/extra.pi": rule[0]}, errors)
        self.assertIn(f"{path}: missing reach direct observation_fixture", errors)
        self.assertIn(f"studies/extra.pi: reach direct observation_fixture belongs in {path}", errors)

    def test_observation_writers_reject_an_extra_callback_or_closure(self):
        program = """
            skill pair_remember(before,value) -> Any { return observation_commit(before,value) }
            skill factory() -> Any { return {"save": ACTION} }
            skill invoke(cb,x) -> Any { return cb(null,x) }
            skill main() -> Any {
              do pair_remember(null,1)
              return invoke(factory()["save"],42)
            }
        """
        # Execute with a harmless stand-in, then trace the same caller
        # against the real observation writer and its profile dependencies.
        library = {}
        for path in ("examples/native/rt.pi", "src/pi/chatprofile.pi", "src/pi/profilelock.pi",
                     "src/pi/observations.pi", "src/pi/discoverybook.pi"):
            library.update(Reader((ROOT / path).read_text(encoding="utf-8")).skills)
        for action, caller in (("pair_remember", None), ("observation_commit", "invoke"),
                               ("fn(before,x) => observation_commit(before,x)", "factory@1")):
            with self.subTest(action=action):
                source = program.replace("ACTION", action)
                self.assert_native("skill observation_commit(before,x) -> Any { return x }\n" + source)
                calls, _ = trace({**library, **Reader(source).skills}, builtins={"read_file", "read_at", "write_file"})
                errors = []
                enforce_boundaries("experiment", calls, errors)
                routes = observation_access({"experiment": calls})["experiment"]["observation_commit"]
                self.assertEqual(routes["pair_remember"], ["main", "pair_remember", "observation_commit"])
                if caller:
                    self.assertEqual(errors, [
                        f"experiment: {caller} bypasses the shared entry to observation_commit"])
                    self.assertEqual(routes[caller][-2:], [caller, "observation_commit"])
                else:
                    self.assertEqual(errors, [])

    def test_fixture_permission_is_bound_to_the_actual_driver_and_its_main(self):
        for path, caller, allowed in (("examples/native/discoverynight.pi", "main", True),
                                      ("studies/discoverynight.pi", "main", False),
                                      ("examples/native/discoverynight.pi", "main@1", False)):
            with self.subTest(path=path, caller=caller):
                errors = []
                enforce_boundaries("discoverynight", {caller: ["observation_fixture"]}, errors, path)
                self.assertEqual(errors, [] if allowed else [
                    f"discoverynight: {caller} bypasses the shared entry to observation_fixture"])

    def test_publication_must_verify_both_journals_and_the_record_itself(self):
        required = {"observation_journal", "discovery_journal", "discovery_record", "observation_lock", "rt_deploy_unlock"}
        writes = {"discovery_path", "rt_append_file", "rt_profile_kind", "rt_file_size"}
        for missing in required:
            with self.subTest(missing=missing):
                calls = {"observation_save": writes | (required - {missing}), "other": [missing]}
                errors = []
                enforce_boundaries("study", calls, errors)
                expected = [f"study: observation_save must call {missing} directly"]
                if missing == "observation_lock":
                    expected.append("study: other bypasses the shared entry to observation_lock")
                self.assertEqual(errors, expected)

    def test_preview_cannot_acquire_the_journal_writer_lock_via_a_helper(self):
        calls = {"task_preview": ["helper"], "helper": ["rt_deploy_lock"]}
        errors = []
        enforce_boundaries("trial", calls, errors)
        self.assertEqual(errors, ["trial: read-only path reaches a writer: task_preview -> helper -> rt_deploy_lock"])

    def test_closure_cannot_expose_a_private_resolver_or_state_writer(self):
        for target in ("profile_path", "observation_path", "discovery_path", "observation_save", "cog_save"):
            with self.subTest(target=target):
                source = """
                    skill TARGET(x) -> Any { return x }
                    skill main() -> Any {
                      let op = TARGET
                      let callback = fn(x) => op(x)
                      return callback(42)
                    }
                """.replace("TARGET", target)
                calls, _ = trace(Reader(source).skills)
                errors = []
                enforce_boundaries("study", calls, errors)
                self.assertIn(f"study: main@1 bypasses the shared entry to {target}", errors)

    def test_a_valid_forecast_cannot_stand_in_for_a_checked_goal(self):
        calls = {"world_compare": {"world_forecasts"},
                 "world_forecasts": {"evidence_inputs", "swc_readings"}}
        errors = []
        enforce_boundaries("study", calls, errors)
        self.assertEqual(errors, ["study: world_compare must call evidence_inputs directly"])
        calls["world_compare"].add("evidence_inputs")
        errors.clear()
        enforce_boundaries("study", calls, errors)
        self.assertEqual(errors, [])

    def test_valid_path_cannot_hide_a_returned_or_parallel_bypass(self):
        template = """
            skill world_trace(x) -> Any { return x + 1 }
            skill evidence_decide(x) -> Any { return world_trace(x) }
            skill world_decision(x) -> Any { return evidence_decide(x) }
            skill dispatch() -> Any { return {"step": SELECT} }
            skill main() -> Any {
              let initial = world_decision(40)
              let op = dispatch()["step"]
              BODY
            }
        """
        for action in ("world_trace", "world_decision"):
            for body in ("return op(initial)",
                         "par for f in [op] -> y { let y = f(initial) } return y[0]"):
                with self.subTest(action=action, body=body):
                    source = template.replace("SELECT", action).replace("BODY", body)
                    if not body.startswith("par "):
                        self.assert_native(source)
                    calls, sites = trace(Reader(source).skills)
                    self.assertIn([action], sites.values())
                    errors = []
                    enforce_boundaries("study", calls, errors)
                    self.assertEqual(errors, ["study: main bypasses the shared entry to world_trace"]
                                     if action == "world_trace" else [])

    def test_read_only_authority_rejects_file_effect_hidden_in_callback(self):
        program = """
            skill invoke(op) -> Any { return op(42) }
            skill evidence_resolve() -> Any {
              let write = fn(x) { do write_file("memory", str(x)) return x }
              let read = fn(x) { return x }
              return invoke(CHOSEN)
            }
            skill main() -> Any { return evidence_resolve() }
        """
        for action in ("write", "read"):
            source = program.replace("CHOSEN", action)
            self.assert_native(source)
            calls, _ = trace(Reader(source).skills, builtins={"write_file", "str"})
            errors = []
            enforce_boundaries("study", calls, errors)
            if action == "write":
                self.assertEqual(len(errors), 1)
                self.assertIn("evidence_resolve -> invoke -> evidence_resolve@1 -> rt_write_file", errors[0])
            else:
                self.assertEqual(errors, [])

    def test_explicit_do_rebinds_a_put_method_receiver(self):
        program = """
            skill wanted(x) -> Any { return x + 1 }
            skill dormant(x) -> Any { return x - 1 }
            skill main() -> Any {
              let ops = {"read": dormant}
              do ops.put("read", wanted)
              let run = ops["read"]
              return run(41)
            }
        """
        self.assert_native(program)
        calls, sites = trace(Reader(program).skills)
        self.assertEqual(sites, {"main.run": ["wanted"]})
        self.assertNotIn("dormant", calls)

    def test_new_driver_cannot_hide_an_indirect_write_behind_a_valid_reader(self):
        # The new executable has no entry in the named contract table.
        # Use a leaf writer here. A composite writer like body_commit has
        # its own direct-call contract, independent of callback resolution.
        template = """
            skill verify(x) -> Any { return x }
            skill rt_append_file(x) -> Any { return x }
            skill dispatch(read) -> Any { return read(42) }
            skill task_preview() -> Any { return dispatch(CHOSEN) }
            skill main() -> Any {
              do verify(1)
              do rt_append_file(1)
              return task_preview()
            }
        """
        for target in ("verify", "rt_append_file"):
            program = template.replace("CHOSEN", target)
            calls, _ = trace(Reader(program).skills)
            errors = []
            enforce_boundaries("experiment", calls, errors)
            if target == "verify":
                self.assertFalse(errors)
            else:
                self.assertEqual(len(errors), 1)
                self.assertIn("task_preview -> dispatch -> rt_append_file", errors[0])

    def test_prediction_history_cannot_bypass_admission_via_a_callback(self):
        program = """
            skill prediction_remember(x) -> Any { return x }
            skill prediction_accept(x) -> Any { return prediction_remember(x) }
            skill main() -> Any {
              do prediction_accept(1)
              let record = prediction_remember
              return record(42)
            }
        """
        calls, _ = trace(Reader(program).skills)
        errors = []
        enforce_boundaries("experiment", calls, errors)
        self.assertEqual(len(errors), 1)
        self.assertIn("main bypasses the shared entry to prediction_remember", errors[0])

    def assert_native(self, program, expected=b"42"):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "callback.pi"
            target = source.with_suffix(COMPILER.suffix)
            source.write_bytes(program.encode())
            subprocess.run([COMPILER, source, target], cwd=ROOT, check=True, capture_output=True)
            self.assertEqual(subprocess.check_output([target], cwd=folder).strip(), expected)

    def test_stored_returned_and_invoked_are_distinct(self):
        calls, sites = trace(Reader(PROGRAM).skills)
        self.assertEqual(sites, {"forward.callback": ["factory@2"]})
        self.assertEqual(calls["factory@2"], ["wanted"])
        self.assertNotIn("wanted", calls["factory"])
        self.assertTrue(set(calls).isdisjoint({"unused", "decoy", "another", "factory@1"}))
        self.assert_native(PROGRAM)

    def test_rebinding_cannot_change_a_closure_or_an_earlier_invocation(self):
        program = """
            skill wanted(x) -> Any { return x + 1 }
            skill decoy(x) -> Any { return x - 100 }
            skill main() -> Any {
              let action = wanted
              let frozen = fn(x) => action(x)
              let action = decoy
              let run = frozen
              let first = run(41)
              let run = {}["missing"]
              if run != null { return run(first) }
              return first
            }
        """
        self.assert_native(program)
        evidence = {}
        calls, sites = trace(Reader(program).skills, evidence=evidence)
        self.assertNotIn("decoy", calls)
        self.assertEqual(sites, {"main.run": ["main@1"], "main@1.action": ["wanted"]})
        self.assertEqual(evidence["main.run"],
                         {"status": "partial", "invocations": 2, "resolved": 1})

    def test_nested_updates_and_unpacking_reach_only_the_replacement(self):
        program = """
            skill wanted(x) -> Any { return x + 1 }
            skill decoy(x) -> Any { return x - 100 }
            skill main() -> Any {
              let jobs = []
              jobs.push(decoy)
              jobs.extend([{"read": decoy, "write": decoy}])
              jobs[1]["read"] = wanted
              let (unused, tool) = jobs
              let ops = [[[[[[[[]]]]]]]]
              ops[0][0][0][0][0][0][0] ++= [tool]
              let run = ops[0][0][0][0][0][0][0][0]["read"]
              return run(41)
            }
        """
        self.assert_native(program)
        calls, sites = trace(Reader(program).skills)
        self.assertEqual(sites, {"main.run": ["wanted"]})
        self.assertNotIn("decoy", calls)

    def test_only_concrete_inputs_explain_empty_bindings(self):
        program = """
            skill maybe(f) -> Any { if typeof(f) != "fn" { return 42 } return f(1) }
            skill main() -> Any { return maybe(SOURCE) }
        """
        for value, expected in (("null", "null"), ("[1, 2]", "data"),
                                ('{"other": null}["missing"]', "unknown")):
            with self.subTest(value=value):
                evidence = {}
                _, sites = trace(Reader(program.replace("SOURCE", value)).skills, evidence=evidence)
                self.assertEqual(sites, {"maybe.f": []})
                self.assertEqual(evidence["maybe.f"]["status"], expected)

    def test_new_caller_cannot_borrow_an_optional_argument(self):
        program = """
            skill discovery_resolve(compare) -> Any {
              for x in [42] {
                if compare == null { continue }
                return compare(x)
              }
              return 42
            }
            skill other() -> Any { return discovery_resolve({}["missing"]) }
            skill main() -> Any {
              do discovery_resolve(null)
              return other()
            }
        """
        self.assert_native(program)
        evidence = {}
        site = "discovery_resolve.compare"
        trace(Reader(program.replace("return other()", "return 42")).skills, evidence=evidence)
        self.assertEqual(evidence[site]["status"], "null")
        _, sites = trace(Reader(program).skills, evidence=evidence)
        self.assertEqual(sites, {site: []})
        self.assertEqual(evidence[site]["status"], "partial")

    def test_two_known_indices_do_not_select_every_sibling(self):
        # analogycheck passes text_tasks()[0] and [3] to examples_of.
        program = """
            skill first(x) -> Any { return x + 1 }
            skill second(x) -> Any { return x + 2 }
            skill decoy(x) -> Any { return x - 100 }
            skill tasks() -> Any { return [[0, first], [1, decoy], [2, second]] }
            skill examples_of(f, x) -> Any { return f(x) }
            skill main() -> Any {
              let y = examples_of(tasks()[0][1], 39)
              return examples_of(tasks()[2][1], y)
            }
        """
        self.assert_native(program)
        calls, sites = trace(Reader(program).skills)
        self.assertEqual(sites, {"examples_of.f": ["first", "second"]})
        self.assertNotIn("decoy", calls)

    def test_shallow_selection_cannot_hide_a_deeper_branch(self):
        program = """
            skill first(x) -> Any { return x - 100 }
            skill second(x) -> Any { return x + 1 }
            skill main() -> Any {
              let ops = {"direct": first, "deep": [[[[second]]]]}
              let f = if arg(1) != null { ops["direct"] } else { ops["deep"][0][0][0][0] }
              return f(41)
            }
        """
        self.assert_native(program)
        self.assertEqual(trace(Reader(program).skills)[1], {"main.f": ["first", "second"]})

    def test_named_call_and_captured_reference_have_different_precedence(self):
        program = """
            skill named(x) -> Any { return x + 1 }
            skill replacement(x) -> Any { return x + 2 }
            skill main() -> Any {
              let named = replacement
              let invoke = fn(x) { let ref = named return ref(x) }
              return invoke(named(39))
            }
        """
        self.assert_native(program)
        calls, sites = trace(Reader(program).skills)
        self.assertEqual(calls["main"], ["main@1", "named"])
        self.assertEqual(sites["main@1.ref"], ["replacement"])

    def test_same_binding_can_dispatch_at_more_than_one_arity(self):
        program = """
            skill invoke(f, args) -> Any {
              if len(args) == 0 { return f() }
              if len(args) == 1 { return f(args[0]) }
              return f(args[0], args[1])
            }
            skill main() -> Any {
              return invoke(fn() => 1, []) + invoke(fn(x) => x + 1, [40])
            }
        """
        self.assert_native(program)
        evidence = {}
        _, sites = trace(Reader(program).skills, evidence=evidence)
        self.assertEqual(sites, {"invoke.f": ["main@1", "main@2"]})
        self.assertEqual(evidence["invoke.f"]["status"], "bound")

    def test_one_entry_cannot_supply_another_entrys_callback(self):
        skills = Reader(PROGRAM).skills
        self.assertEqual(trace(skills, "another")[1], {"forward.callback": ["decoy"]})
        self.assertNotIn("decoy", trace(skills)[0])
        changed = PROGRAM.replace("return callback(x)", "let saved = callback return x")
        calls, sites = trace(Reader(changed).skills)
        self.assertFalse(sites)
        self.assertNotIn("wanted", calls)

    def test_named_functions_capture_and_list_assignment(self):
        calls, sites = trace(Reader("""
            skill plus(x) -> Any { return x + 1 }
            skill minus(x) -> Any { return x - 1 }
            skill wrap(run) -> Any { return x => run(x) }
            skill main() -> Any {
              let jobs = [[0, minus], [1, wrap(plus)]]
              let invoke = jobs[1][1]
              return invoke(5)
            }
        """).skills)
        self.assertEqual(sites["wrap@1.run"], ["plus"])
        self.assertEqual(sites["main.invoke"], ["wrap@1"])
        self.assertNotIn("minus", calls)

    def test_negative_branch_does_not_hide_following_calls(self):
        calls, sites = trace(Reader("""
            skill observe(x) -> Any { return x }
            skill decide(x) -> Any { return x }
            skill main() -> Any {
              let x = if not false { -1 } else { 0 }
              let apply_rule = decide
              return apply_rule(observe(x))
            }
        """).skills)
        self.assertEqual(calls["main"], ["decide", "observe"])
        self.assertEqual(sites, {"main.apply_rule": ["decide"]})

    def test_indirect_return_forwards_the_next_callback(self):
        _, sites = trace(Reader("""
            skill value(x) -> Any { return x }
            skill maker() -> Any { return value }
            skill main() -> Any {
              let build = maker
              let execute = build()
              return execute(1)
            }
        """).skills)
        self.assertEqual(sites, {"main.build": ["maker"], "main.execute": ["value"]})

    def test_walk_collection_positions_back_to_the_original_callback(self):
        program = """
            skill wanted(x) -> Any { return x + 1 }
            skill decoy(x) -> Any { return x - 100 }
            skill load() -> Any { return [decoy, wanted] }
            skill main() -> Any {
              let jobs = [decoy, wanted]
              let frozen = jobs
              jobs.reverse()
              let a = jobs[0]
              let b = reverse(load())[0]
              let c = slice(load(), 1)[0]
              let d = frozen.get(-1)
              let e = ([wanted] * 3)[2]
              jobs[-1] = wanted
              let f = jobs[1]
              let g = slice([decoy, wanted, decoy], -2, -1)[0]
              return a(b(c(d(e(f(g(35)))))))
            }
        """
        self.assert_native(program)
        calls, sites = trace(Reader(program).skills)
        self.assertEqual(sites, {"main." + letter: ["wanted"] for letter in "abcdefg"})
        self.assertNotIn("decoy", calls)

    def test_values_and_exact_map_keys_preserve_slots_across_updates(self):
        program = """
            skill wanted(x) -> Any { return x + 1 }
            skill decoy(x) -> Any { return x - 100 }
            skill main() -> Any {
              let ops = {"read": decoy, "*": decoy, "1": wanted}
              ops["read"] = wanted
              let ops = put(ops, 1, decoy)
              let a = values(ops)[0]
              let b = ops["1"]
              let c = ops["read"]
              return a(b(c(39)))
            }
        """
        self.assert_native(program)
        calls, sites = trace(Reader(program).skills)
        self.assertEqual(sites, {"main." + letter: ["wanted"] for letter in "abc"})
        self.assertNotIn("decoy", calls)

    def test_loop_exits_retain_bindings_before_later_overwrites(self):
        program = """
            skill first(x) -> Any { return x + 1 }
            skill second(x) -> Any { return x + 2 }
            skill fallback(x) -> Any { return x - 100 }
            skill main() -> Any {
              let a = fallback
              let b = fallback
              for (read in [first]) {
                for k in [1] {
                  let a = read
                  if k == 1 { break }
                  let a = fallback
                }
                let b = second
                if 1.5 > 1 && true { continue }
                let b = fallback
              }
              return a(b(39))
            }
        """
        self.assert_native(program)
        _, sites = trace(Reader(program).skills)
        # The analysis also includes a possible zero-iteration path.
        self.assertEqual(sites["main.a"], ["fallback", "first"])
        self.assertEqual(sites["main.b"], ["fallback", "second"])

    def test_comprehensions_invoke_callbacks_in_the_generated_closures(self):
        program = """
            skill wanted(x) -> Any { return x + 1 }
            skill decoy(x) -> Any { return x - 100 }
            skill main() -> Any {
              let read = decoy
              let a = [read(20) for read in [wanted] if read(0) > 0]
              return a[0] + sum(f(20) for row in [[wanted]] for f in row)
            }
        """
        self.assert_native(program)
        # pic lowers these forms to ordinary calls into the injected runtime.
        runtime = Reader((ROOT / "examples/native/rt.pi").read_text(encoding="utf-8")).skills
        calls, sites = trace({**runtime, **Reader(program).skills})
        self.assertEqual(calls["main"], ["filter", "map", "reduce"])
        self.assertNotIn("decoy", calls)
        self.assertEqual(sites["main@1.read"], ["wanted"])
        self.assertEqual(sites["main@2.read"], ["wanted"])
        self.assertEqual(sites["main@3@1.f"], ["wanted"])

    def test_comprehension_returns_a_flat_list_of_captured_callbacks(self):
        program = """
            skill wanted(x) -> Any { return x + 1 }
            skill decoy(x) -> Any { return x - 100 }
            skill main() -> Any {
              let shift = 2
              let items = [fn(x) => f(x) + shift for f in [wanted]]
              let shift = 0
              let call = items[0]
              if (shift as int) mod 2 == 0 { return call(39) }
              let call = decoy
              return 0
            }
        """
        self.assert_native(program)
        runtime = Reader((ROOT / "examples/native/rt.pi").read_text(encoding="utf-8")).skills
        calls, sites = trace({**runtime, **Reader(program).skills})
        self.assertNotIn("decoy", calls)
        self.assertEqual(sites["main.call"], ["main@1@1"])
        self.assertEqual(sites["main@1@1.f"], ["wanted"])

    def test_iteration_join_and_guarded_null_slot(self):
        calls, sites = trace(Reader("""
            skill first(x) -> Any { return x }
            skill second(x) -> Any { return x + 1 }
            skill maybe(check) -> Any { if check == null { return 0 } return check(1) }
            skill main() -> Any {
              let rows = append([["a", first]], ["b", second])
              for row in rows { let read = row[1] do read(1) }
              return maybe(null)
            }
        """).skills)
        self.assertEqual(sites["main.read"], ["first", "second"])
        self.assertEqual(sites["maybe.check"], [])
        self.assertEqual(calls["maybe"], [])

    def test_comments_strings_and_uninvoked_callbacks_cannot_supply_proof(self):
        calls, sites = trace(Reader("""
            skill verify(x) -> Any { return x }
            skill main() -> Any {
              // verify(1)
              let doc = 'verify(2)' # verify(3)
              let help = "verify(4)"
              let f = (x) => x // verify(5)
              return 0
            }
        """).skills)
        self.assertEqual(calls, {"main": []})
        self.assertFalse(sites)

    def test_native_builtin_precedes_named_skill_except_in_raw_code(self):
        # self imports ocr.pi's ASCII chr, but object_word calls the
        # compiler's Unicode primitive. Raw runtime code skips that table.
        program = """
            skill chr(x) -> Any { return "2" }
            skill rt_probe(x) -> Any { return chr(x) }
            skill main() -> Any {
              let chr = fn(x) => "invalid"
              return chr(52) ++ rt_probe(99)
            }
        """
        self.assert_native(program)
        calls, sites = trace(Reader(program).skills, builtins={"chr"})
        self.assertEqual(calls, {"main": ["rt_probe"], "rt_probe": ["chr"], "chr": []})
        self.assertFalse(sites)


if __name__ == "__main__":
    unittest.main()
