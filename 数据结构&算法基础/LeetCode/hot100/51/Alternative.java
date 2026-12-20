class Solution {
    private void dfs(
        int r, int taken, int l, int u, int[] cols, String[] lines, List<List<String>> out) {
        int n = cols.length;
        if (r == n) {
            List<String> board = new ArrayList<>(n);
            for (int j : cols)
                board.add(lines[j]);
            out.add(board);
            if (cols[0] < n / 2) {
                List<String> other = new ArrayList<>(n);
                for (int j : cols)
                    other.add(lines[n - 1 - j]);
                out.add(other);
            }
            return;
        }
        for (int free = ((1 << n) - 1) & ~(taken | l | u); free != 0; free &= free - 1) {
            int bit = free & -free;
            cols[r] = Integer.numberOfTrailingZeros(bit);
            dfs(r + 1, taken | bit, (l | bit) << 1, (u | bit) >>> 1, cols, lines, out);
        }
    }
    public List<List<String>> solveNQueens(int n) {
        List<List<String>> out = new ArrayList<>();
        String[] lines = new String[n];
        char[] row = new char[n];
        Arrays.fill(row, '.');
        for (int j = 0; j < n; ++j) {
            row[j] = 'Q';
            lines[j] = new String(row);
            row[j] = '.';
        }
        int[] cols = new int[n];
        for (int j = 0; j < (n + 1) / 2; j++) {
            int bit = 1 << j;
            cols[0] = j;
            dfs(1, bit, bit << 1, bit >>> 1, cols, lines, out);
        }
        return out;
    }
}
