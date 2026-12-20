class Solution {
    public void wallsAndGates(int[][] rooms) {
        int m = rooms.length;
        if (m == 0) return;
        int n = rooms[0].length, head = 0, tail = 0;
        int[] q = new int[m * n];
        int d[] = {-1, 0, 1, 0, -1};
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (rooms[i][j] == 0) q[tail++] = i * n + j;
        while (head < tail) {
            int p = q[head++], r = p / n, c = p % n;
            for (int k = 0; k < 4; k++) {
                int i = r + d[k], j = c + d[k + 1];
                if (i >= 0 && i < m && j >= 0 && j < n && rooms[i][j] == Integer.MAX_VALUE) {
                    rooms[i][j] = rooms[r][c] + 1;
                    q[tail++] = i * n + j;
                }
            }
        }
    }
}
