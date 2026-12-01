/** Run lazy task factories with a bounded number of unfinished executions.
 *
 * Results follow input order and use the Promise.allSettled result shape.
 * A timeout wrapper cannot cancel the work it wraps: a slot remains occupied
 * until the promise returned by the task settles. Tasks must return that promise.
 */
export async function runLimited(tasks, concurrency = 2) {
  if (!Array.isArray(tasks)) {
    throw new TypeError("tasks must be an array of lazy task functions");
  }
  const pending = Array.from(tasks);
  if (pending.some((task) => typeof task !== "function")) {
    throw new TypeError("tasks must be an array of lazy task functions");
  }
  if (!Number.isSafeInteger(concurrency) || concurrency < 1) {
    throw new RangeError("concurrency must be a positive safe integer");
  }
  const results = new Array(pending.length);
  let next = 0;

  async function worker() {
    while (next < pending.length) {
      // JavaScript runs this synchronous claim without an intervening await.
      const index = next++;
      try {
        const value = await pending[index]();
        results[index] = { status: "fulfilled", value };
      } catch (reason) {
        results[index] = { status: "rejected", reason };
      }
    }
  }

  await Promise.all(
    Array.from({ length: Math.min(concurrency, pending.length) }, () => worker()),
  );
  return results;
}
