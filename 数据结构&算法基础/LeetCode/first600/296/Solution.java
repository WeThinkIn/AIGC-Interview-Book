class Solution {
    public int minTotalDistance(int[][] grid) {
        int m = grid.length, n = grid[0].length, count = 0;
        int[] rows = new int[m], cols = new int[n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (grid[i][j] == 1) {
                    rows[i]++;
                    cols[j]++;
                    count++;
                }
        int ans = 0, s = 0;
        for (int x : rows) {
            s += x;
            ans += Math.min(s, count - s);
        }
        s = 0;
        for (int x : cols) {
            s += x;
            ans += Math.min(s, count - s);
        }
        return ans;
    }
}
