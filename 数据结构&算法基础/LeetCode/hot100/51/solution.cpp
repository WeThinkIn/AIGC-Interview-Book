class Solution {
public:
    vector<vector<string>> solveNQueens(int n) {
        vector<vector<string>> out;
        vector<string> board(n, string(n, '.'));
        unsigned full = (1u << n) - 1;
        auto dfs = [&](auto&& self, int row, unsigned col, unsigned a, unsigned b) -> void {
            if (row == n) {
                out.push_back(board);
                return;
            }
            for (unsigned open = full & ~(col | a | b); open; open &= open - 1) {
                unsigned bit = open & -open;
                int j = __builtin_ctz(bit);
                board[row][j] = 'Q';
                self(self, row + 1, col | bit, (a | bit) << 1, (b | bit) >> 1);
                board[row][j] = '.';
            }
        };
        dfs(dfs, 0, 0, 0, 0);
        return out;
    }
};
