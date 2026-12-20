class Solution {
public:
    int longestValidParentheses(string s) {
        int best = 0, left = 0, right = 0;
        for (auto c : s) {
            if (c == '(')
                left++;
            else
                right++;
            if (left == right)
                best = max(best, 2 * left);
            else if (right > left)
                left = right = 0;
        }
        left = right = 0;
        for (int i = int(s.size()) - 1; i >= 0; i--) {
            if (s[i] == '(')
                left++;
            else
                right++;
            if (left == right)
                best = max(best, 2 * left);
            else if (left > right)
                left = right = 0;
        }
        return best;
    }
};
