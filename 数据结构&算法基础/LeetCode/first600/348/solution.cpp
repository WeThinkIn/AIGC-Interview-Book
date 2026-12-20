class TicTacToe {
    int n, diag = 0, anti = 0;
    vector<int> rows, cols;

public:
    TicTacToe(int n) : n(n), rows(n), cols(n) {}
    int move(int row, int col, int player) {
        int x = player == 1 ? 1 : -1;
        rows[row] += x;
        cols[col] += x;
        if (row == col) diag += x;
        if (row + col == n - 1) anti += x;
        return abs(rows[row]) == n || abs(cols[col]) == n || abs(diag) == n || abs(anti) == n
                   ? player
                   : 0;
    }
};
