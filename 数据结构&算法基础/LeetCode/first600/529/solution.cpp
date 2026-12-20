class Solution {
public:
    vector<vector<char>> updateBoard(vector<vector<char>>& board, vector<int>& click) {
        int m = board.size(), n = board[0].size(), r = click[0], c = click[1];
        if (board[r][c] == 'M') {
            board[r][c] = 'X';
            return board;
        }
        vector<int> q(m * n);
        int head = 0, tail = 0;
        q[tail++] = r * n + c;
        board[r][c] = 'B';
        while (head < tail) {
            int val = q[head++], count = 0;
            r = val / n;
            c = val % n;
            int u = max(0, r - 1), v = min(m - 1, r + 1), l = max(0, c - 1), h = min(n - 1, c + 1);
            for (int i = u; i <= v; i++)
                for (int j = l; j <= h; j++)
                    if (board[i][j] == 'M') count++;
            if (count != 0) {
                board[r][c] = (char)('0' + count);
                continue;
            }
            for (int i = u; i <= v; i++)
                for (int j = l; j <= h; j++)
                    if (board[i][j] == 'E') {
                        board[i][j] = 'B';
                        q[tail++] = i * n + j;
                    }
        }
        return board;
    }
};
