class Solution {
    public int maxCount(int m, int n, int[][] ops) {
        for (int[] p : ops) {
            m = Math.min(m, p[0]);
            n = Math.min(n, p[1]);
        }
        return m * n;
    }
}
