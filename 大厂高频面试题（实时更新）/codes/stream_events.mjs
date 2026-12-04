/**
 * Bounded SSE text parser and tool-argument assembler.
 *
 * Node 18+ or a browser with TextDecoder. This is not an EventSource replacement:
 * HTTP, authentication, reconnect, persistence, and tool execution belong to the
 * caller. Character budgets count UTF-16 code units. onRetry receives decimal
 * text so the caller can impose its own supported timer range.
 */
export class SSEParser {
  #decoder = new TextDecoder("utf-8");
  #line = [];
  #lineLength = 0;
  #skipLF = false;
  #data = [];
  #dataLength = 0;
  #type = "";
  #id = "";
  #ended = false;
  #onEvent;
  #onRetry;
  #maxLineChars;
  #maxEventChars;
  lastEventId = "";

  constructor({
    onEvent,
    onRetry = () => {},
    maxLineChars = 65_536,
    maxEventChars = 262_144,
  }) {
    if (typeof onEvent !== "function" || typeof onRetry !== "function") {
      throw new TypeError("Callbacks must be functions");
    }
    for (const size of [maxLineChars, maxEventChars]) {
      if (!Number.isSafeInteger(size) || size <= 0) {
        throw new RangeError("Character budgets must be positive safe integers");
      }
    }
    this.#onEvent = onEvent;
    this.#onRetry = onRetry;
    this.#maxLineChars = maxLineChars;
    this.#maxEventChars = maxEventChars;
  }

  feed(bytes) {
    if (this.#ended) throw new Error("Parser already ended");
    this.#consume(this.#decoder.decode(bytes, { stream: true }));
  }

  end() {
    if (this.#ended) return;
    this.#consume(this.#decoder.decode());
    // EOF is not an empty line: an incomplete event must not be dispatched.
    this.#line = [];
    this.#data = [];
    this.#ended = true;
  }

  #consume(text) {
    for (const character of text) {
      if (this.#skipLF) {
        this.#skipLF = false;
        if (character === "\n") continue;
      }
      if (character === "\r" || character === "\n") {
        const line = this.#line.join("");
        this.#line = [];
        this.#lineLength = 0;
        this.#skipLF = character === "\r";
        this.#processLine(line);
      } else {
        this.#line.push(character);
        this.#lineLength += character.length;
        if (this.#lineLength > this.#maxLineChars) {
          throw new RangeError("SSE line exceeds its character budget");
        }
      }
    }
  }

  #processLine(line) {
    if (line === "") {
      this.lastEventId = this.#id;
      const event = this.#data.length
        ? {
            type: this.#type || "message",
            data: this.#data.join("\n"),
            lastEventId: this.lastEventId,
          }
        : null;
      this.#data = [];
      this.#dataLength = 0;
      this.#type = "";
      if (event !== null) this.#onEvent(event);
      return;
    }
    if (line.startsWith(":")) return;
    const colon = line.indexOf(":");
    const field = colon < 0 ? line : line.slice(0, colon);
    let value = colon < 0 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") {
      this.#type = value;
    } else if (field === "data") {
      this.#dataLength += value.length + 1;
      if (this.#dataLength > this.#maxEventChars) {
        throw new RangeError("SSE event exceeds its character budget");
      }
      this.#data.push(value);
    } else if (field === "id" && !value.includes("\0")) {
      this.#id = value;
    } else if (field === "retry" && /^[0-9]+$/.test(value)) {
      this.#onRetry(value);
    }
  }
}

export class ToolArgumentAssembler {
  #calls = new Map();
  #maxChars;
  #maxCalls;

  constructor({ maxChars = 65_536, maxCalls = 64 } = {}) {
    for (const size of [maxChars, maxCalls]) {
      if (!Number.isSafeInteger(size) || size <= 0) {
        throw new RangeError("Budgets must be positive safe integers");
      }
    }
    this.#maxChars = maxChars;
    this.#maxCalls = maxCalls;
  }

  #key({ runId, attemptId, callId }) {
    const values = [runId, attemptId, callId];
    if (values.some((value) => typeof value !== "string" || value.length === 0)) {
      throw new TypeError("runId, attemptId, and callId must be nonempty strings");
    }
    return JSON.stringify(values);
  }

  /** seq is a zero-based, contiguous sequence defined by the host per call. */
  push({ seq, delta, ...identity }) {
    const key = this.#key(identity);
    if (!Number.isSafeInteger(seq) || seq < 0 || typeof delta !== "string") {
      throw new TypeError("Expected a nonnegative sequence and a string delta");
    }
    let state = this.#calls.get(key);
    if (!state) {
      if (seq !== 0) throw new Error("Missing initial parameter event");
      if (this.#calls.size >= this.#maxCalls) {
        throw new RangeError("Too many tool calls");
      }
      state = { chunks: [], size: 0, complete: false, value: undefined };
      this.#calls.set(key, state);
    }
    if (seq < state.chunks.length) {
      if (state.chunks[seq] !== delta) throw new Error("Conflicting replay");
      return false;
    }
    if (seq !== state.chunks.length) throw new Error("Missing parameter event");
    if (state.complete) throw new Error("Parameters already completed");
    if (state.size + delta.length > this.#maxChars) {
      throw new RangeError("Tool arguments exceed their character budget");
    }
    state.chunks.push(delta);
    state.size += delta.length;
    return true;
  }

  /** Call only after the provider's explicit parameter-completed event. */
  finish(identity) {
    const state = this.#calls.get(this.#key(identity));
    if (!state) throw new Error("Unknown tool call");
    if (state.complete) return state.value;
    const value = JSON.parse(state.chunks.join(""));
    if (value === null || typeof value !== "object" || Array.isArray(value)) {
      throw new TypeError("Tool arguments must be a JSON object");
    }
    state.value = value;
    state.complete = true;
    return value;
  }

  /** Release a finished/abandoned call after its replay window is managed elsewhere. */
  release(identity) {
    return this.#calls.delete(this.#key(identity));
  }
}
