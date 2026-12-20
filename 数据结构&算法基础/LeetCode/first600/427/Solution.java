class Solution {
    private Node dfs(int[][] s, int i, int j, int w) {
        int count = s[i + w][j + w] - s[i + w][j] - s[i][j + w] + s[i][j];
        if (count == 0 || count == w * w) return new Node(count != 0, true);
        int h = w / 2;
        return new Node(false, false, dfs(s, i, j, h), dfs(s, i, j + h, h), dfs(s, i + h, j, h),
            dfs(s, i + h, j + h, h));
    }
    public Node construct(int[][] grid) {
        int n = grid.length;
        int[][] s = new int[n + 1][n + 1];
        for (int i = 0; i < n; i++) {
            int sum = 0;
            for (int j = 0; j < n; j++) {
                sum += grid[i][j];
                s[i + 1][j + 1] = s[i][j + 1] + sum;
            }
        }
        return dfs(s, 0, 0, n);
    }
}
