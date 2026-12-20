class Solution {
    public int orangesRotting(int[][] grid) {
        int m = grid.length, n = grid[0].length, fresh = 0, time = 0;
        int[] qr = new int[m * n], qc = new int[m * n];
        int size = 0, start = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (grid[i][j] == 2) {
                    qr[size] = i;
                    qc[size++] = j;
                } else if (grid[i][j] == 1)
                    fresh++;
            }
        while (fresh > 0 && start < size) {
            int end = size;
            while (start < end) {
                int x = qr[start], y = qc[start++];
                if (x > 0 && grid[x - 1][y] == 1) {
                    grid[x - 1][y] = 2;
                    qr[size] = x - 1;
                    qc[size++] = y;
                }
                if (x + 1 < m && grid[x + 1][y] == 1) {
                    grid[x + 1][y] = 2;
                    qr[size] = x + 1;
                    qc[size++] = y;
                }
                if (y > 0 && grid[x][y - 1] == 1) {
                    grid[x][y - 1] = 2;
                    qr[size] = x;
                    qc[size++] = y - 1;
                }
                if (y + 1 < n && grid[x][y + 1] == 1) {
                    grid[x][y + 1] = 2;
                    qr[size] = x;
                    qc[size++] = y + 1;
                }
            }
            time++;
            fresh -= size - end;
        }
        return fresh == 0 ? time : -1;
    }
}
