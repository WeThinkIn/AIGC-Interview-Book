class Solution {
public:
    int longestValidParentheses(string s) {
        vector<unsigned short> dp(s.size() + 1);
        int best = 0;
        for (int i = 1; i < s.size(); ++i) {
            if (s[i] == '(') continue;
            int match = i - dp[i] - 1;
            if (match >= 0 && s[match] == '(') {
                int len = dp[match] + dp[i] + 2;
                dp[i + 1] = len;
                best = max(best, len);
            }
        }
        return best;
    }
};
