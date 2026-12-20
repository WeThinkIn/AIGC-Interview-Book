class Solution {
    public int nthSuperUglyNumber(int n, int[] primes) {
        int m = primes.length;
        int[] at = new int[m], a = new int[n];
        long[] next = new long[m];
        Arrays.fill(next, 1);
        a[0] = 1;
        for (int i = 1; i < n; i++) {
            long best = Integer.MAX_VALUE;
            for (int j = 0; j < m; j++) {
                if (next[j] == a[i - 1]) next[j] = (long) primes[j] * a[at[j]++];
                best = Math.min(best, next[j]);
            }
            a[i] = (int) best;
        }
        return a[n - 1];
    }
}
