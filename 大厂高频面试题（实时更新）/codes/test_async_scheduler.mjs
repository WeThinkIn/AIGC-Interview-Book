import assert from "node:assert/strict";
import { test } from "node:test";
import { runLimited } from "./async_scheduler.mjs";

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((yes, no) => {
    resolve = yes;
    reject = no;
  });
  return { promise, resolve, reject };
}

const flush = () => new Promise((resolve) => setImmediate(resolve));

test("two unfinished tasks block the third, each settlement opens one slot", async () => {
  const gates = Array.from({ length: 4 }, deferred);
  const started = [];
  const run = runLimited(gates.map((gate, i) => () => {
    started.push(i);
    return gate.promise;
  }));
  assert.deepEqual(started, [0, 1]);
  gates[1].resolve("second");
  await flush();
  assert.deepEqual(started, [0, 1, 2]);
  const failure = new Error("failed third");
  gates[2].reject(failure);
  await flush();
  assert.deepEqual(started, [0, 1, 2, 3]);
  gates[3].resolve("fourth");
  gates[0].resolve("first");
  assert.deepEqual(await run, [
    { status: "fulfilled", value: "first" },
    { status: "fulfilled", value: "second" },
    { status: "rejected", reason: failure },
    { status: "fulfilled", value: "fourth" },
  ]);
});

test("synchronous throws and rejected promises do not leak capacity", async () => {
  const err = new Error("sync");
  const out = await runLimited([
    () => { throw err; },
    () => Promise.reject("async"),
    () => 42,
  ], 1);
  assert.deepEqual(out, [
    { status: "rejected", reason: err },
    { status: "rejected", reason: "async" },
    { status: "fulfilled", value: 42 },
  ]);
});

test("a successful task may return undefined or a thenable", async () => {
  const out = await runLimited([() => undefined, () => ({ then: (ok) => ok(7) })]);
  assert.deepEqual(out, [
    { status: "fulfilled", value: undefined },
    { status: "fulfilled", value: 7 },
  ]);
});

test("empty input does not invoke any task", async () => {
  assert.deepEqual(await runLimited([]), []);
});

test("concurrency never exceeds its bound over many failures and successes", async () => {
  let active = 0;
  let peak = 0;
  const tasks = Array.from({ length: 100 }, (_, i) => async () => {
    active += 1;
    peak = Math.max(peak, active);
    try {
      await flush();
      if (i % 7 === 0) throw new Error(String(i));
      return i;
    } finally {
      active -= 1;
    }
  });
  const out = await runLimited(tasks, 3);
  assert.equal(peak, 3);
  assert.equal(active, 0);
  assert.equal(out.filter((x) => x.status === "rejected").length, 15);
  for (let i = 0; i < out.length; i += 1) {
    if (i % 7 !== 0) assert.equal(out[i].value, i);
  }
});

test("invalid input is rejected before starting any task", async () => {
  let calls = 0;
  const task = () => { calls += 1; };
  await assert.rejects(runLimited([task, Promise.resolve(1)]), TypeError);
  await assert.rejects(runLimited(new Array(2)), TypeError);
  for (const bound of [0, -1, 1.5, NaN, Infinity, "2"]) {
    await assert.rejects(runLimited([task], bound), RangeError);
  }
  assert.equal(calls, 0);
});

test("the task list is captured before caller mutation", async () => {
  const gate = deferred();
  const tasks = [() => gate.promise, () => "original"];
  const run = runLimited(tasks, 1);
  tasks[1] = () => "replacement";
  tasks.push(() => "extra");
  gate.resolve("first");
  assert.deepEqual((await run).map((x) => x.value), ["first", "original"]);
});
