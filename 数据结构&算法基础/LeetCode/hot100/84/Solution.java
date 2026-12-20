class Solution {
    public int largestRectangleArea(int[] heights) {
        int n = heights.length, top = 0, best = 0;
        int[] pos = new int[n];
        for (int i = 0; i <= n; i++) {
            int h = i == n ? 0 : heights[i];
            while (top > 0 && heights[pos[top - 1]] >= h) {
                int x = heights[pos[--top]], l = top == 0 ? -1 : pos[top - 1];
                best = Math.max(best, x * (i - l - 1));
            }
            if (i < n)
                pos[top++] = i;
        }
        return best;
    }
}
