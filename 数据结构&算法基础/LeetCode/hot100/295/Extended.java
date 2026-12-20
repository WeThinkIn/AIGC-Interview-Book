class MedianFinder {
    private static final int U = 200001;
    private final int[] sums = new int[U + 1];
    private int size;
    public MedianFinder() {}
    public void addNum(int num) {
        ++size;
        for (int i = num + 100001; i <= U; i += i & -i)
            ++sums[i];
    }
    private int kth(int k) {
        int at = 0;
        for (int step = Integer.highestOneBit(U); step != 0; step >>= 1) {
            int next = at + step;
            if (next <= U && sums[next] < k) {
                at = next;
                k -= sums[next];
            }
        }
        return at - 100000;
    }
    public double findMedian() {
        int a = kth((size + 1) / 2);
        if (size % 2 != 0) return a;
        return (a + kth(size / 2 + 1)) * 0.5;
    }
}
