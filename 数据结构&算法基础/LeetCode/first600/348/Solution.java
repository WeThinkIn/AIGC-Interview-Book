class TicTacToe {
    private final int n;
    private int diag, anti;
    private final int[] rows, cols;
    public TicTacToe(int n) {
        this.n = n;
        rows = new int[n];
        cols = new int[n];
    }
    public int move(int row, int col, int player) {
        int x = player == 1 ? 1 : -1;
        rows[row] += x;
        cols[col] += x;
        if (row == col) diag += x;
        if (row + col == n - 1) anti += x;
        return Math.abs(rows[row]) == n || Math.abs(cols[col]) == n || Math.abs(diag) == n
                || Math.abs(anti) == n
            ? player
            : 0;
    }
}
