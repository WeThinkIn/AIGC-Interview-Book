class Solution {
    public int numIslands(char[][] grid) {
        int m = grid.length, n = grid[0].length, count = 0;
        int[] work = new int[m * n], dir = {-1, 0, 1, 0, -1};
        int top = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (grid[i][j] != '1')
                    continue;
                count++;
                grid[i][j] = '0';
                work[top++] = i * n + j;
                while (top > 0) {
                    int p = work[--top];
                    for (int k = 0; k < 4; k++) {
                        int r = p / n + dir[k], c = p % n + dir[k + 1];
                        if (r >= 0 && r < m && c >= 0 && c < n && grid[r][c] == '1') {
                            grid[r][c] = '0';
                            work[top++] = r * n + c;
                        }
                    }
                }
            }
        return count;
    }
}
