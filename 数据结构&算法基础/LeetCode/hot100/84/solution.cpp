class Solution {
public:
    int largestRectangleArea(vector<int>& heights) {
        int n = heights.size(), top = 0, best = 0;
        vector<int> pos(n);
        for (int i = 0; i <= n; i++) {
            int h = i == n ? 0 : heights[i];
            while (top > 0 && heights[pos[top - 1]] >= h) {
                int x = heights[pos[--top]], l = top == 0 ? -1 : pos[top - 1];
                best = max(best, x * (i - l - 1));
            }
            if (i < n) pos[top++] = i;
        }
        return best;
    }
};
