class Solution {
    public int trapRainWater(int[][] heightMap) {
        int m = heightMap.length, n = heightMap[0].length, ans = 0;
        PriorityQueue<int[]> q = new PriorityQueue<>((a, b) -> Integer.compare(a[0], b[0]));
        boolean[][] seen = new boolean[m][n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (i == 0 || j == 0 || i == m - 1 || j == n - 1) {
                    q.add(new int[] {heightMap[i][j], i, j});
                    seen[i][j] = true;
                }
        int[] d = {0, 1, 0, -1, 0};
        while (!q.isEmpty()) {
            int[] p = q.remove();
            int h = p[0];
            for (int k = 0; k < 4; k++) {
                int i = p[1] + d[k], j = p[2] + d[k + 1];
                if (i < 0 || i >= m || j < 0 || j >= n || seen[i][j]) continue;
                seen[i][j] = true;
                int x = heightMap[i][j];
                ans += Math.max(0, h - x);
                q.add(new int[] {Math.max(x, h), i, j});
            }
        }
        return ans;
    }
}
