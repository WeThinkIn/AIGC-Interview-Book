class Solution {
    public int findIntegers(int n) {
        int[] dp = new int[31];
        dp[0] = 1;
        dp[1] = 2;
        for (int i = 2; i <= 30; i++)
            dp[i] = dp[i - 1] + dp[i - 2];
        int ans = 0;
        boolean last = false;
        for (int i = 30; i >= 0; i--) {
            if ((n & (1 << i)) == 0) {
                last = false;
                continue;
            }
            ans += dp[i];
            if (last) return ans;
            last = true;
        }
        return ans + 1;
    }
}
