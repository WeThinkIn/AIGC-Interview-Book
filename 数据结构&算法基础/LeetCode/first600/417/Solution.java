class Solution {
    public List<List<Integer>> pacificAtlantic(int[][] heights) {
        int m = heights.length, n = heights[0].length;
        int[] mark = new int[m * n], q = new int[m * n], d = {0, 1, 0, -1, 0};
        for (int bit = 1; bit <= 2; bit++) {
            int head = 0, tail = 0;
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                    if (bit == 1 ? i == 0 || j == 0 : i == m - 1 || j == n - 1) {
                        mark[i * n + j] |= bit;
                        q[tail++] = i * n + j;
                    }
            while (head < tail) {
                int v = q[head++], r = v / n, c = v % n;
                for (int k = 0; k < 4; k++) {
                    int i = r + d[k], j = c + d[k + 1];
                    if (i >= 0 && i < m && j >= 0 && j < n && (mark[i * n + j] & bit) == 0
                        && heights[i][j] >= heights[r][c]) {
                        mark[i * n + j] |= bit;
                        q[tail++] = i * n + j;
                    }
                }
            }
        }
        List<List<Integer>> ans = new ArrayList<>();
        for (int k = 0; k < m * n; k++)
            if (mark[k] == 3) ans.add(Arrays.asList(k / n, k % n));
        return ans;
    }
}
