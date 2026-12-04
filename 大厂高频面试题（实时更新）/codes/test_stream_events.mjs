import assert from "node:assert/strict";
import test from "node:test";
import { SSEParser, ToolArgumentAssembler } from "./stream_events.mjs";

const encoder = new TextEncoder();

function parse(chunks) {
  const events = [];
  const retries = [];
  const parser = new SSEParser({
    onEvent: (event) => events.push(event),
    onRetry: (milliseconds) => retries.push(milliseconds),
  });
  for (const chunk of chunks) parser.feed(chunk);
  parser.end();
  return { events, retries, lastEventId: parser.lastEventId };
}

test("UTF-8, BOM, CRLF, CR and LF survive every byte boundary", () => {
  const bytes = encoder.encode(
    "\uFEFF:心跳\r\nid: 7\r\nevent: delta\r\ndata: 上海🙂\r\ndata: 第二行\r\n\r\n" +
      "retry: 1500\rdata:后续\r\r",
  );
  const expected = {
    events: [
      { type: "delta", data: "上海🙂\n第二行", lastEventId: "7" },
      { type: "message", data: "后续", lastEventId: "7" },
    ],
    retries: ["1500"],
    lastEventId: "7",
  };
  for (let cut = 0; cut <= bytes.length; cut += 1) {
    assert.deepEqual(parse([bytes.slice(0, cut), bytes.slice(cut)]), expected);
  }
  assert.deepEqual(
    parse(Array.from(bytes, (byte) => Uint8Array.of(byte))),
    expected,
  );
});

test("empty data is an event; comments, unknown fields and invalid retry are not", () => {
  const result = parse([
    encoder.encode(": comment\nretry: 12x\nID: ignored\ndata\n\n"),
  ]);
  assert.deepEqual(result.events, [{ type: "message", data: "", lastEventId: "" }]);
  assert.deepEqual(result.retries, []);
});

test("ID-only blocks persist ID; empty ID resets; NUL-containing ID is ignored", () => {
  const result = parse([
    encoder.encode("id: abc\n\nid: bad\0id\ndata: x\n\nid:\ndata: y\n\n"),
  ]);
  assert.deepEqual(result.events, [
    { type: "message", data: "x", lastEventId: "abc" },
    { type: "message", data: "y", lastEventId: "" },
  ]);
});

test("EOF does not dispatch incomplete events or advance their event ID", () => {
  assert.deepEqual(parse([encoder.encode("id: 9\ndata: half\n")]), {
    events: [],
    retries: [],
    lastEventId: "",
  });
});

test("line and event budgets bound buffering", () => {
  const lineParser = new SSEParser({ onEvent() {}, maxLineChars: 4 });
  assert.throws(() => lineParser.feed(encoder.encode("12345")), RangeError);
  const eventParser = new SSEParser({ onEvent() {}, maxEventChars: 4 });
  assert.throws(() => eventParser.feed(encoder.encode("data: ab\ndata: cd\n")), RangeError);
});

test("interleaved calls stay separate and replay does not duplicate deltas", () => {
  const assembler = new ToolArgumentAssembler();
  const a = { runId: "r1", attemptId: "a1", callId: "c1" };
  const b = { runId: "r1", attemptId: "a1", callId: "c2" };
  assert.equal(assembler.push({ ...a, seq: 0, delta: '{"city":"' }), true);
  assembler.push({ ...b, seq: 0, delta: '{"count":2}' });
  assembler.push({ ...a, seq: 1, delta: '上海"}' });
  assert.equal(assembler.push({ ...a, seq: 1, delta: '上海"}' }), false);
  assert.deepEqual(assembler.finish(a), { city: "上海" });
  assert.deepEqual(assembler.finish(b), { count: 2 });
  assert.throws(() => assembler.push({ ...a, seq: 1, delta: "changed" }), /Conflicting/);
  assert.throws(() => assembler.push({ ...a, seq: 2, delta: "extra" }), /completed/);
});

test("gaps, attempts, incomplete JSON and non-object arguments are explicit errors", () => {
  const assembler = new ToolArgumentAssembler();
  const identity = { runId: "r", attemptId: "old", callId: "call" };
  assembler.push({ ...identity, seq: 0, delta: '{"x":' });
  assert.throws(() => assembler.finish(identity), SyntaxError);
  assert.throws(() => assembler.push({ ...identity, seq: 2, delta: "1}" }), /Missing/);
  assert.throws(
    () => assembler.push({ ...identity, attemptId: "new", seq: 1, delta: "1}" }),
    /Missing initial/,
  );
  assembler.push({ ...identity, seq: 1, delta: "1}" });
  assert.deepEqual(assembler.finish(identity), { x: 1 });
  const other = { ...identity, callId: "array" };
  assembler.push({ ...other, seq: 0, delta: "[]" });
  assert.throws(() => assembler.finish(other), /JSON object/);
});

test("argument and call budgets are enforced", () => {
  const assembler = new ToolArgumentAssembler({ maxChars: 2, maxCalls: 1 });
  const identity = { runId: "r", attemptId: "a", callId: "c" };
  assembler.push({ ...identity, seq: 0, delta: "{}" });
  assert.throws(() => assembler.push({ ...identity, seq: 1, delta: "x" }), RangeError);
  assert.throws(
    () => assembler.push({ ...identity, callId: "other", seq: 0, delta: "{}" }),
    RangeError,
  );
  assert.equal(assembler.release(identity), true);
  assert.equal(assembler.release(identity), false);
});
