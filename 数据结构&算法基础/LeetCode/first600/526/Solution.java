class Solution {
    public int countArrangement(int n) {
        int[] mask = new int[n + 1], dp = new int[1 << n];
        for (int i = 1; i <= n; i++)
            for (int v = 1; v <= n; v++)
                if (i % v == 0 || v % i == 0) mask[i] |= 1 << (v - 1);
        dp[0] = 1;
        for (int s = 0; s + 1 < dp.length; s++) {
            int avail = mask[1 + Integer.bitCount(s)] & ~s;
            for (int x = avail; x != 0; x &= x - 1)
                dp[s | (x & -x)] += dp[s];
        }
        return dp[dp.length - 1];
    }
}
