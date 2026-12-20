class Solution {
public:
    void solve(vector<vector<char>>& board) {
        int m = board.size(), n = board[0].size();
        vector<int> q;
        auto add = [&](int i, int j) {
            if (i >= 0 && i < m && j >= 0 && j < n && board[i][j] == 'O') {
                board[i][j] = '#';
                q.push_back(i * n + j);
            }
        };
        for (int i = 0; i < m; i++) {
            add(i, 0);
            add(i, n - 1);
        }
        for (int j = 0; j < n; j++) {
            add(0, j);
            add(m - 1, j);
        }
        for (int p = 0; p < q.size(); p++) {
            int i = q[p] / n, j = q[p] % n;
            add(i + 1, j);
            add(i - 1, j);
            add(i, j + 1);
            add(i, j - 1);
        }
        for (auto& row : board)
            for (char& c : row) c = c == '#' ? 'O' : 'X';
    }
};
