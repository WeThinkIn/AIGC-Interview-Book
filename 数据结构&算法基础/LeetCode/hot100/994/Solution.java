class Solution {
    public int orangesRotting(int[][] grid) {
        int m = grid.length, n = grid[0].length;
        int[] queue = new int[m * n], dir = {-1, 0, 1, 0, -1};
        int fresh = 0, front = 0, back = 0, minute = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (grid[i][j] == 1) fresh++;
                if (grid[i][j] == 2) queue[back++] = i * n + j;
            }
        while (front < back && fresh > 0) {
            minute++;
            int end = back;
            while (front < end) {
                int u = queue[front++];
                for (int k = 0; k < 4; k++) {
                    int x = u / n + dir[k], y = u % n + dir[k + 1];
                    if (x >= 0 && x < m && y >= 0 && y < n && grid[x][y] == 1) {
                        grid[x][y] = 2;
                        fresh--;
                        queue[back++] = x * n + y;
                    }
                }
            }
        }
        return fresh == 0 ? minute : -1;
    }
}
