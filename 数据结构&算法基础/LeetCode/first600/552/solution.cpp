class Solution {
public:
    int checkRecord(int n) {
        int mod = 1000000007;
        long long a[6][6] = {}, v[6] = {1};
        for (int i = 0; i < 6; i++) {
            a[i / 3 * 3][i] = 1;
            if (i < 3) a[3][i] = 1;
            if (i % 3 < 2) a[i + 1][i] = 1;
        }
        while (n > 0) {
            if ((n & 1) != 0) {
                long long w[6] = {};
                for (int i = 0; i < 6; i++)
                    for (int j = 0; j < 6; j++)
                        w[i] = (w[i] + a[i][j] * v[j]) % mod;
                copy(w, w + 6, v);
            }
            n >>= 1;
            if (n == 0) break;
            long long b[6][6] = {};
            for (int i = 0; i < 6; i++)
                for (int k = 0; k < 6; k++)
                    for (int j = 0; j < 6; j++)
                        b[i][j] = (b[i][j] + a[i][k] * a[k][j]) % mod;
            for (int i = 0; i < 6; i++)
                copy(b[i], b[i] + 6, a[i]);
        }
        long long ans = 0;
        for (long long x : v)
            ans += x;
        return (int)(ans % mod);
    }
};
