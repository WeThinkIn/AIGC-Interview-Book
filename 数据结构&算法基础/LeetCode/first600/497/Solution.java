class Solution {
    private final int[][] rects;
    private final long[] prefix;
    public Solution(int[][] rects) {
        this.rects = rects;
        prefix = new long[rects.length];
        long s = 0;
        for (int i = 0; i < rects.length; i++) {
            var r = rects[i];
            s += (long) (r[2] - r[0] + 1) * (r[3] - r[1] + 1);
            prefix[i] = s;
        }
    }
    public int[] pick() {
        long k =
            java.util.concurrent.ThreadLocalRandom.current().nextLong(prefix[prefix.length - 1]);
        int i = Arrays.binarySearch(prefix, k + 1);
        if (i < 0) i = ~i;
        if (i > 0) k -= prefix[i - 1];
        int[] r = rects[i];
        int w = r[2] - r[0] + 1;
        return new int[] {r[0] + (int) (k % w), r[1] + (int) (k / w)};
    }
}
