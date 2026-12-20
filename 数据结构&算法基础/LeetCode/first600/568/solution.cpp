class Solution {
public:
    int maxVacationDays(vector<vector<int>>& flights, vector<vector<int>>& days) {
        int n = days.size();
        vector<int> dp(n, -1);
        dp[0] = 0;
        for (int w = 0; w < days[0].size(); w++) {
            vector<int> next(n, -1);
            for (int i = 0; i < n; i++)
                if (dp[i] >= 0)
                    for (int j = 0; j < n; j++)
                        if (i == j || flights[i][j] != 0)
                            next[j] = max(next[j], dp[i] + days[j][w]);
            dp.swap(next);
        }
        int best = 0;
        for (int x : dp)
            best = max(best, x);
        return best;
    }
};
