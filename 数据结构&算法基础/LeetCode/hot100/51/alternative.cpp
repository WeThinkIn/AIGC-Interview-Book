class Solution {
public:
    vector<vector<string>> solveNQueens(int n) {
        vector<vector<string>> result;
        vector<string> board(n, string(n, '.'));
        unsigned mask = (1u << n) - 1;
        auto dfs = [&](auto&& self, int r, unsigned cols, unsigned a, unsigned b,
                       bool mirror) -> void {
            if (r == n) {
                result.push_back(board);
                if (mirror) {
                    result.push_back(board);
                    for (auto& row : result.back())
                        reverse(row.begin(), row.end());
                }
                return;
            }
            for (unsigned free = mask & ~(cols | a | b); free; free &= free - 1) {
                unsigned bit = free & -free;
                int j = __builtin_ctz(bit);
                board[r][j] = 'Q';
                self(self, r + 1, cols | bit, (a | bit) << 1, (b | bit) >> 1, mirror);
                board[r][j] = '.';
            }
        };
        for (int j = 0; j < (n + 1) / 2; j++) {
            unsigned bit = 1u << j;
            board[0][j] = 'Q';
            dfs(dfs, 1, bit, bit << 1, bit >> 1, j < n / 2);
            board[0][j] = '.';
        }
        return result;
    }
};
