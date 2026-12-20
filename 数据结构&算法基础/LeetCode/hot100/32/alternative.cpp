class Solution {
public:
    int longestValidParentheses(string s) {
        int n = s.size();
        vector<int> positions(n + 1);
        int top = 0, answer = 0;
        positions[0] = -1;
        for (int i = 0; i < n; i++) {
            if (s[i] == '(')
                positions[++top] = i;
            else if (top == 0)
                positions[0] = i;
            else {
                int length = i - positions[--top];
                if (length > answer) answer = length;
            }
        }
        return answer;
    }
};
