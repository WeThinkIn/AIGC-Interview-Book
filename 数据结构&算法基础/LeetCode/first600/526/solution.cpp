class Solution {
public:
    int countArrangement(int n) {
        vector<int> mask(n + 1), dp(1 << n);
        for (int i = 1; i <= n; i++)
            for (int v = 1; v <= n; v++)
                if (i % v == 0 || v % i == 0) mask[i] |= 1 << (v - 1);
        dp[0] = 1;
        for (int s = 0; s + 1 < dp.size(); s++) {
            int avail = mask[1 + __builtin_popcount(s)] & ~s;
            for (int x = avail; x; x &= x - 1)
                dp[s | (x & -x)] += dp[s];
        }
        return dp.back();
    }
};
