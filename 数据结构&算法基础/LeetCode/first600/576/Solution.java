class Solution {
    public int findPaths(int m, int n, int maxMove, int startRow, int startColumn) {
        int[] a = new int[m * n], b = new int[m * n];
        int mod = 1000000007;
        for (int step = 0; step < maxMove; step++) {
            for (int r = 0; r < m; r++)
                for (int c = 0; c < n; c++) {
                    int p = r * n + c;
                    long ways = (r == 0 ? 1 : a[p - n]) + (r == m - 1 ? 1 : a[p + n]);
                    ways += (c == 0 ? 1 : a[p - 1]) + (c == n - 1 ? 1 : a[p + 1]);
                    b[p] = (int) (ways % mod);
                }
            int[] t = a;
            a = b;
            b = t;
        }
        return a[startRow * n + startColumn];
    }
}
