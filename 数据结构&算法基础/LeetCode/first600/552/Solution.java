class Solution {
    public int checkRecord(int n) {
        int mod = 1000000007;
        long[][] a = new long[6][6];
        long[] v = {1, 0, 0, 0, 0, 0};
        for (int i = 0; i < 6; i++) {
            a[i / 3 * 3][i] = 1;
            if (i < 3) a[3][i] = 1;
            if (i % 3 < 2) a[i + 1][i] = 1;
        }
        while (n > 0) {
            if ((n & 1) != 0) {
                long[] w = new long[6];
                for (int i = 0; i < 6; i++)
                    for (int j = 0; j < 6; j++)
                        w[i] = (w[i] + a[i][j] * v[j]) % mod;
                v = w;
            }
            n >>= 1;
            if (n == 0) break;
            long[][] b = new long[6][6];
            for (int i = 0; i < 6; i++)
                for (int k = 0; k < 6; k++)
                    for (int j = 0; j < 6; j++)
                        b[i][j] = (b[i][j] + a[i][k] * a[k][j]) % mod;
            a = b;
        }
        long ans = 0;
        for (long x : v)
            ans += x;
        return (int) (ans % mod);
    }
}
