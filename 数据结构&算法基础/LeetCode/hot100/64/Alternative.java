class Solution {
    public int minPathSum(int[][] grid) {
        int n = grid[0].length;
        int[] cost = grid[0].clone();
        for (int j = 1; j < n; ++j)
            cost[j] += cost[j - 1];
        for (int i = 1; i < grid.length; i++) {
            int[] row = grid[i];
            cost[0] += row[0];
            for (int j = 1; j < n; j++) {
                int up = cost[j], left = cost[j - 1];
                cost[j] = (up < left ? up : left) + row[j];
            }
        }
        return cost[n - 1];
    }
}
