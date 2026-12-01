import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.Executor;
import java.util.concurrent.RejectedExecutionException;

/** Per-key FIFO admission, serialized execution, bounded pending tasks per lane.
 * The caller owns the backing executor. Cancelling a future skips work only if
 * execution has not started; it does not interrupt an already running action.
 */
public final class KeyedExecutor<K> {
    private final ConcurrentHashMap<K, Lane> lanes = new ConcurrentHashMap<>();
    private final Executor executor;
    private final int maxPending;

    public KeyedExecutor(Executor executor, int maxPending) {
        this.executor = Objects.requireNonNull(executor);
        if (maxPending <= 0) throw new IllegalArgumentException("maxPending must be positive");
        this.maxPending = maxPending;
    }

    public CompletableFuture<Void> submit(K key, Runnable action) {
        Objects.requireNonNull(key);
        Task task = new Task(Objects.requireNonNull(action));
        for (;;) {
            Lane lane = lanes.computeIfAbsent(key, ignored -> new Lane(key));
            if (lane.enqueue(task)) return task.result;
            lanes.remove(key, lane);
        }
    }

    private final class Lane {
        private final K key;
        private final ArrayDeque<Task> queue = new ArrayDeque<>();
        private boolean running;
        private boolean closed;

        Lane(K key) { this.key = key; }

        boolean enqueue(Task task) {
            boolean start = false;
            boolean rejected = false;
            synchronized (this) {
                if (closed) return false;
                if (queue.size() >= maxPending) {
                    rejected = true;
                } else {
                    queue.addLast(task);
                    if (!running) { running = true; start = true; }
                }
            }
            // Complete outside the lock: dependent callbacks may execute inline.
            if (rejected) {
                task.result.completeExceptionally(new RejectedExecutionException("lane is full"));
            } else if (start) {
                try { executor.execute(this::drain); }
                catch (RejectedExecutionException error) { rejectPending(error); }
            }
            return true;
        }

        void drain() {
            for (;;) {
                Task task;
                synchronized (this) {
                    task = queue.pollFirst();
                    if (task == null) { closed = true; running = false; }
                }
                if (task == null) { lanes.remove(key, this); return; }
                if (!task.result.isCancelled()) {
                    try { task.action.run(); task.result.complete(null); }
                    catch (Throwable error) { task.result.completeExceptionally(error); }
                }
            }
        }

        void rejectPending(Throwable error) {
            List<Task> pending;
            synchronized (this) {
                closed = true;
                running = false;
                pending = new ArrayList<>(queue);
                queue.clear();
            }
            lanes.remove(key, this);
            pending.forEach(task -> task.result.completeExceptionally(error));
        }
    }

    private static final class Task {
        final Runnable action;
        final CompletableFuture<Void> result = new CompletableFuture<>();
        Task(Runnable action) { this.action = action; }
    }
}
