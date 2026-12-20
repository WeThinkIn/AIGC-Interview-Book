class Solution {
    public int maximalRectangle(char[][] matrix) {
        int m = matrix.length, n = matrix[0].length, best = 0;
        int[] h = new int[n + 1], st = new int[n + 1];
        for (int i = 0; i < m; i++) {
            int top = 0;
            for (int j = 0; j <= n; j++) {
                if (j < n)
                    h[j] = matrix[i][j] == '1' ? h[j] + 1 : 0;
                while (top > 0 && h[st[top - 1]] >= h[j]) {
                    int x = st[--top];
                    int left = top == 0 ? -1 : st[top - 1];
                    best = Math.max(best, h[x] * (j - left - 1));
                }
                st[top++] = j;
            }
        }
        return best;
    }
}
