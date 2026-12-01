import assert from "node:assert/strict";

function variableScope() {
  assert.equal(value, undefined);
  var value = 7;
  assert.equal(value, 7);
  assert.throws(() => later, ReferenceError);
  let later = 9;
  return later;
}

const receiver = {
  value: 42,
  ordinary() {
    return this;
  },
  capture() {
    return () => this.value;
  },
};

assert.equal(variableScope(), 9);
assert.equal(receiver.ordinary(), receiver);
const detached = receiver.ordinary;
assert.equal(detached(), undefined);
const arrow = receiver.capture();
assert.equal(arrow.call({ value: -1 }), 42);
assert.throws(() => new arrow(), TypeError);
console.log("PASS: ES-module binding, TDZ, call-site this, lexical this");
