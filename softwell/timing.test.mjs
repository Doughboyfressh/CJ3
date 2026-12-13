import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";

// Node 24 strips TypeScript directly. Resolve the model's extensionless
// local imports in the same way as a TypeScript build.
registerHooks({
  resolve(name, context, next) {
    return next(name.startsWith("./") && !name.endsWith(".ts") ? name + ".ts" : name, context);
  },
});
const { runPi } = await import("./src/pi.ts");
const { SAMPLES } = await import("./src/samples.ts");

function checked(source) {
  const result = runPi(source);
  assert.equal(result.ok, true, result.error);
  assert.equal(result.ssdBytes, Buffer.byteLength(source));
  assert.equal(result.ssdCycles, Math.ceil(result.ssdBytes / 4));
  assert.equal(result.cycles, result.ssdCycles + result.cpu + result.gpuCycles);
  assert.equal(result.gpuCycles, result.events.reduce((n, event) => n + event.cycles, 0));
  assert.equal(result.busBytes, result.events.reduce((n, event) => n + event.bytes, 0));
  let clock = result.ssdCycles;
  for (const event of result.events) {
    assert.ok(event.cycle - event.cycles >= clock);
    clock = event.cycle;
  }
  assert.ok(clock <= result.cycles);
  return result;
}

test("tensor helpers share the clock with the CPU and both attention multiplies", () => {
  for (const [call, cycles] of [
    ["tc_gemm([[3]], [[2]])", 120],
    ["tc_reduce([1, 2])", 132],
    ["tc_attn([[1]], [[2]], [[4]])", 240],
  ]) {
    const result = checked(`# π\nskill main() -> Any { return ${call} }`);
    assert.equal(result.cpu, 1);
    assert.equal(result.gpuCycles, cycles);
    assert.equal(result.events.at(-1).cycle, result.cycles);
    assert.equal(result.busBytes, 0);
    assert.ok(result.isa.some(line => line.includes(call.split("(")[0])));
  }
});

test("helpers and a dot grid charge each phase once, including a helper in the body", () => {
  const result = checked(`skill main() -> Any {
    let a = tc_gemm([[3]], [[2]])
    gpu for i in [0] -> rows { let rows = pi_dot([tc_reduce([1, 2])], a[i]) }
    return tc_reduce(rows)
  }`);
  assert.equal(result.cpu, 3);
  assert.equal(result.macs, 5);
  assert.ok(result.busBytes > 0);
  assert.equal(result.events.length, 16);
  assert.equal(result.events.at(-1).cycle, result.cycles);
});

test("later reductions preserve the largest measured error", () => {
  const first = checked("skill main() -> Any { return tc_reduce([1.23456]) }");
  const both = checked("skill main() -> Any { let a = tc_reduce([1.23456]) return tc_reduce([0]) }");
  assert.ok(first.fp8MaxAbs > 0);
  assert.equal(both.fp8MaxAbs, first.fp8MaxAbs);
  assert.equal(both.gpuCycles, 2 * first.gpuCycles);
});

test("host-only and example programs use the same accounting", () => {
  for (const sample of SAMPLES) assert.equal(checked(sample.source).gpuCycles > 0, sample.id !== "host");
});

test("grid inputs use Pi's floor remainder and list joins", () => {
  const result = checked(`skill main() -> Any {
    let xs = [-13 // 6, -13 % 6] ++ [13 // -6, 13 % -6]
    gpu for i in [0] -> rows { let rows = pi_dot(xs, [1, 1, 1, 1]) }
    return "remainder " ++ xs[1] ++ " and " ++ xs[3]
  }`);
  assert.equal(result.valueText, "remainder 5 and -5");
  assert.equal(result.macs, 4);
  assert.equal(result.cpu, 3);
});
