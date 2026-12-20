class Solution {
public:
    vector<string> wordBreak(string s, vector<string>& wordDict) {
        unordered_set<string> dict(wordDict.begin(), wordDict.end());
        int n = s.size();
        vector<vector<string>> dp(n + 1);
        dp[n] = {""};
        int width = 0;
        for (auto& w : wordDict) width = max(width, (int)w.size());
        for (int i = n - 1; i >= 0; i--)
            for (int j = i + 1; j <= n && j <= i + width; j++) {
                if (dp[j].empty()) continue;
                auto word = s.substr(i, j - i);
                if (!dict.count(word)) continue;
                for (auto& tail : dp[j])
                    dp[i].push_back(tail.empty() ? word : word + " " + tail);
            }
        return dp[0];
    }
};
