class Solution {
    private long key(int a, int b) {
        return ((long) a << 32) | (b & 0xffffffffL);
    }
    public boolean isReflected(int[][] points) {
        Set<Long> set = new HashSet<>();
        int lo = Integer.MAX_VALUE, hi = Integer.MIN_VALUE;
        for (int[] p : points) {
            lo = Math.min(lo, p[0]);
            hi = Math.max(hi, p[0]);
            set.add(key(p[0], p[1]));
        }
        for (int[] p : points)
            if (!set.contains(key(lo + hi - p[0], p[1]))) return false;
        return true;
    }
}
