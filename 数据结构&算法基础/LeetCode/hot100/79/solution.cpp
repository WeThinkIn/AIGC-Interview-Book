class Solution {
public:
    bool exist(vector<vector<char>>& board, string word) {
        int m = board.size(), n = board[0].size();
        if (word.size() > m * n) return false;
        int count[128] = {};
        for (auto& row : board)
            for (char c : row) count[c]++;
        bool flip = count[word.front()] > count[word.back()];
        for (char c : word)
            if (--count[c] < 0) return false;
        if (flip) reverse(word.begin(), word.end());
        auto search = [&](auto&& self, int i, int j, int k) -> bool {
            if (i < 0 || i >= m || j < 0 || j >= n || board[i][j] != word[k]) return false;
            if (k + 1 == word.size()) return true;
            board[i][j] = 0;
            bool ok = self(self, i + 1, j, k + 1) || self(self, i - 1, j, k + 1) ||
                      self(self, i, j + 1, k + 1) || self(self, i, j - 1, k + 1);
            board[i][j] = word[k];
            return ok;
        };
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (search(search, i, j, 0)) return true;
        return false;
    }
};
