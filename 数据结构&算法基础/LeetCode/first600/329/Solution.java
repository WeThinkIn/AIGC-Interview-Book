class Solution {
    public int longestIncreasingPath(int[][] matrix) {
        int m = matrix.length, n = matrix[0].length;
        int[] degree = new int[m * n], q = new int[m * n];
        int d[] = {-1, 0, 1, 0, -1};
        int head = 0, tail = 0, depth = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                int id = i * n + j;
                for (int k = 0; k < 4; k++) {
                    int r = i + d[k], c = j + d[k + 1];
                    if (r >= 0 && r < m && c >= 0 && c < n && matrix[r][c] > matrix[i][j])
                        degree[id]++;
                }
                if (degree[id] == 0) q[tail++] = id;
            }
        while (head < tail) {
            int stop = tail;
            depth++;
            while (head < stop) {
                int id = q[head++], i = id / n, j = id % n;
                for (int k = 0; k < 4; k++) {
                    int r = i + d[k], c = j + d[k + 1];
                    if (r >= 0 && r < m && c >= 0 && c < n && matrix[r][c] < matrix[i][j]
                        && --degree[r * n + c] == 0)
                        q[tail++] = r * n + c;
                }
            }
        }
        return depth;
    }
}
