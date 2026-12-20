class Solution {
public:
    int findRotateSteps(string ring, string key) {
        int n = ring.size(), inf = 100000000;
        vector<int> dp(n, inf);
        dp[0] = 0;
        char prev = 0;
        for (char c : key) {
            if (c == prev) continue;
            prev = c;
            for (int j = 1; j < 2 * n; j++) {
                int i = j % n;
                dp[i] = min(dp[i], dp[(i + n - 1) % n] + 1);
            }
            for (int j = 2 * n - 2; j >= 0; j--) {
                int i = j % n;
                dp[i] = min(dp[i], dp[(i + 1) % n] + 1);
            }
            for (int i = 0; i < n; i++)
                if (ring[i] != c) dp[i] = inf;
        }
        int best = inf;
        for (int cost : dp)
            best = min(best, cost);
        return best + key.size();
    }
};
