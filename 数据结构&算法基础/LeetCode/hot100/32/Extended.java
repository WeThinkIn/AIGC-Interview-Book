class Solution {
    public int longestValidParentheses(String s) {
        int n = s.length(), best = 0;
        short[] dp = new short[n + 1];
        for (int i = 1; i < n; i++) {
            if (s.charAt(i) != ')') continue;
            int left = i - dp[i] - 1;
            if (left >= 0 && s.charAt(left) == '(') {
                int length = dp[left] + dp[i] + 2;
                dp[i + 1] = (short) length;
                if (length > best) best = length;
            }
        }
        return best;
    }
}
