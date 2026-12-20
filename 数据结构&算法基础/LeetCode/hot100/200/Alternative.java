class Solution {
    public int numIslands(char[][] grid) {
        int m = grid.length, n = grid[0].length, answer = 0;
        int[] work = new int[2 * m * n + 1];
        for (int r = 0; r < m; r++) {
            for (int c = 0; c < n; c++) {
                if (grid[r][c] != '1') continue;
                answer++;
                int top = 0;
                work[top++] = r * n + c;
                while (top > 0) {
                    int key = work[--top], row = key / n, col = key % n;
                    char[] line = grid[row];
                    if (line[col] != '1') continue;
                    while (col > 0 && line[col - 1] == '1')
                        col--;
                    for (; col < n && line[col] == '1'; ++col) {
                        line[col] = '0';
                        if (row > 0 && grid[row - 1][col] == '1') work[top++] = (row - 1) * n + col;
                        if (row + 1 < m && grid[row + 1][col] == '1')
                            work[top++] = (row + 1) * n + col;
                    }
                }
            }
        }
        return answer;
    }
}
