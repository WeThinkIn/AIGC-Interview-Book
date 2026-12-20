class MedianFinder {
    private static final class Heap {
        int[] a = new int[16];
        int n = 0;
        final boolean lower;
        Heap(boolean lower) {
            this.lower = lower;
        }
        boolean higher(int x, int y) {
            return lower ? x > y : x < y;
        }
        void add(int x) {
            if (n == a.length) a = Arrays.copyOf(a, n * 2);
            int i = n++;
            while (i > 0) {
                int parent = (i - 1) / 2;
                if (!higher(x, a[parent])) break;
                a[i] = a[parent];
                i = parent;
            }
            a[i] = x;
        }
        int pop() {
            int y = a[0], x = a[--n], i = 0;
            while (2 * i + 1 < n) {
                int child = 2 * i + 1;
                if (child + 1 < n && higher(a[child + 1], a[child])) child++;
                if (!higher(a[child], x)) break;
                a[i] = a[child];
                i = child;
            }
            a[i] = x;
            return y;
        }
    }
    private final Heap left = new Heap(true), right = new Heap(false);
    public MedianFinder() {}
    public void addNum(int num) {
        if (left.n == 0 || num <= left.a[0])
            left.add(num);
        else
            right.add(num);
        if (left.n > right.n + 1)
            right.add(left.pop());
        else if (right.n > left.n)
            left.add(right.pop());
    }
    public double findMedian() {
        return left.n > right.n ? left.a[0] : ((double) left.a[0] + right.a[0]) / 2;
    }
}
