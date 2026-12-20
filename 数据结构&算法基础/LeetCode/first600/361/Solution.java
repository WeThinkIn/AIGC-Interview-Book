class Solution {
    public int maxKilledEnemies(char[][] grid) {
        int m = grid.length;
        if (m == 0) return 0;
        int n = grid[0].length, ans = 0, row = 0;
        int[] col = new int[n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (j == 0 || grid[i][j - 1] == 'W') {
                    row = 0;
                    for (int p = j; p < n && grid[i][p] != 'W'; p++)
                        if (grid[i][p] == 'E') row++;
                }
                if (i == 0 || grid[i - 1][j] == 'W') {
                    col[j] = 0;
                    for (int p = i; p < m && grid[p][j] != 'W'; p++)
                        if (grid[p][j] == 'E') col[j]++;
                }
                if (grid[i][j] == '0') ans = Math.max(ans, row + col[j]);
            }
        return ans;
    }
}
