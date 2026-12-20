class Solution {
    public int findRotateSteps(String ring, String key) {
        int n = ring.length(), inf = 100000000;
        int[] dp = new int[n];
        Arrays.fill(dp, inf);
        dp[0] = 0;
        char prev = 0;
        for (int t = 0; t < key.length(); t++) {
            char c = key.charAt(t);
            if (c == prev) continue;
            prev = c;
            for (int j = 1; j < 2 * n; j++) {
                int i = j % n;
                dp[i] = Math.min(dp[i], dp[(i + n - 1) % n] + 1);
            }
            for (int j = 2 * n - 2; j >= 0; j--) {
                int i = j % n;
                dp[i] = Math.min(dp[i], dp[(i + 1) % n] + 1);
            }
            for (int i = 0; i < n; i++)
                if (ring.charAt(i) != c) dp[i] = inf;
        }
        int best = inf;
        for (int cost : dp)
            best = Math.min(best, cost);
        return best + key.length();
    }
}
