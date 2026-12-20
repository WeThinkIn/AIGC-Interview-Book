class Solution {
public:
    int maximalRectangle(vector<vector<char>>& matrix) {
        int m = matrix.size(), n = matrix[0].size(), best = 0;
        vector<int> h(n + 1), st(n + 1);
        for (int i = 0; i < m; i++) {
            int top = 0;
            for (int j = 0; j <= n; j++) {
                if (j < n) h[j] = matrix[i][j] == '1' ? h[j] + 1 : 0;
                while (top > 0 && h[st[top - 1]] >= h[j]) {
                    int x = st[--top];
                    int left = top == 0 ? -1 : st[top - 1];
                    best = max(best, h[x] * (j - left - 1));
                }
                st[top++] = j;
            }
        }
        return best;
    }
};
