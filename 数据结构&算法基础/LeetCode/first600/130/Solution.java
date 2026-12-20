class Solution {
    public void solve(char[][] board) {
        int m = board.length, n = board[0].length;
        int[] q = new int[m * n], d = {0, 1, 0, -1, 0};
        int end = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if ((i == 0 || i == m - 1 || j == 0 || j == n - 1) && board[i][j] == 'O') {
                    board[i][j] = '#';
                    q[end++] = i * n + j;
                }
        for (int p = 0; p < end; p++)
            for (int k = 0; k < 4; k++) {
                int i = q[p] / n + d[k], j = q[p] % n + d[k + 1];
                if (i >= 0 && i < m && j >= 0 && j < n && board[i][j] == 'O') {
                    board[i][j] = '#';
                    q[end++] = i * n + j;
                }
            }
        for (char[] row : board)
            for (int j = 0; j < n; j++) row[j] = row[j] == '#' ? 'O' : 'X';
    }
}
