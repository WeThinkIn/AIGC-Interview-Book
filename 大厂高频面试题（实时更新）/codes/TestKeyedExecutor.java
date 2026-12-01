import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;

public final class TestKeyedExecutor {
    static void check(boolean condition) { if (!condition) throw new AssertionError(); }
    static void await(CountDownLatch latch) {
        try { check(latch.await(10, TimeUnit.SECONDS)); }
        catch (InterruptedException error) { Thread.currentThread().interrupt(); throw new AssertionError(error); }
    }

    public static void main(String[] args) throws Exception {
        ExecutorService pool = Executors.newFixedThreadPool(4);
        try {
            KeyedExecutor<String> keyed = new KeyedExecutor<>(pool, 20000);
            List<Integer> order = Collections.synchronizedList(new ArrayList<>());
            List<CompletableFuture<Void>> futures = new ArrayList<>();
            AtomicInteger active = new AtomicInteger();
            for (int i = 0; i < 10000; i++) {
                int item = i;
                futures.add(keyed.submit("same", () -> {
                    check(active.incrementAndGet() == 1);
                    order.add(item);
                    check(active.decrementAndGet() == 0);
                }));
            }
            CompletableFuture.allOf(futures.toArray(new CompletableFuture<?>[0])).get(15, TimeUnit.SECONDS);
            for (int i = 0; i < 10000; i++) check(order.get(i) == i);

            CountDownLatch entered = new CountDownLatch(2), release = new CountDownLatch(1);
            Runnable overlap = () -> { entered.countDown(); await(release); };
            var a = keyed.submit("a", overlap);
            var b = keyed.submit("b", overlap);
            await(entered); release.countDown();
            CompletableFuture.allOf(a, b).get(10, TimeUnit.SECONDS);

            var failure = keyed.submit("same", () -> { throw new IllegalStateException("expected"); });
            try { failure.join(); throw new AssertionError(); }
            catch (CompletionException expected) { check(expected.getCause() instanceof IllegalStateException); }
            keyed.submit("same", () -> {}).get(10, TimeUnit.SECONDS);

            KeyedExecutor<String> rejected = new KeyedExecutor<>(r -> {
                throw new RejectedExecutionException("closed");
            }, 1);
            check(rejected.submit("x", () -> {}).isCompletedExceptionally());

            List<Runnable> deferred = new ArrayList<>();
            KeyedExecutor<String> bounded = new KeyedExecutor<>(deferred::add, 1);
            AtomicInteger ran = new AtomicInteger();
            var first = bounded.submit("x", ran::incrementAndGet);
            check(bounded.submit("x", () -> {}).isCompletedExceptionally());
            check(first.cancel(false)); deferred.remove(0).run(); check(ran.get() == 0);

            KeyedExecutor<String> direct = new KeyedExecutor<>(Runnable::run, 20000);
            direct.submit("x", () -> {
                for (int i = 0; i < 10000; i++) direct.submit("x", ran::incrementAndGet);
            }).join();
            check(ran.get() == 10000);
            System.out.println("PASS: same-key FIFO, cross-key overlap, exception recovery, rejection, cancellation/backpressure, direct-executor drain");
        } finally { pool.shutdownNow(); check(pool.awaitTermination(10, TimeUnit.SECONDS)); }
    }
}
