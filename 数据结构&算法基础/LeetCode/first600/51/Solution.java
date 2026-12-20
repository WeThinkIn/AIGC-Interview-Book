class Solution {
    private void place(int full, int col, int a, int b, int row, String[] lines, String[] board,
        List<List<String>> out) {
        if (col == full) {
            out.add(Arrays.asList(board.clone()));
            return;
        }
        for (int open = full & ~(col | a | b); open != 0; open &= open - 1) {
            int bit = open & -open;
            board[row] = lines[Integer.numberOfTrailingZeros(bit)];
            place(full, col | bit, (a | bit) << 1, (b | bit) >>> 1, row + 1, lines, board, out);
        }
    }

    public List<List<String>> solveNQueens(int n) {
        String[] lines = new String[n];
        char[] s = new char[n];
        Arrays.fill(s, '.');
        for (int i = 0; i < n; i++) {
            s[i] = 'Q';
            lines[i] = new String(s);
            s[i] = '.';
        }
        List<List<String>> out = new ArrayList<>();
        place((1 << n) - 1, 0, 0, 0, 0, lines, new String[n], out);
        return out;
    }
}
