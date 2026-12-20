class Solution {
public:
    bool exist(vector<vector<char>>& board, string word) {
        using Bits = unsigned long long;
        int m = board.size(), n = board[0].size();
        if (word.size() > m * n) return false;
        Bits mask[128] = {};
        int count[128] = {};
        vector<Bits> adj(m * n);
        for (int r = 0; r < m; r++)
            for (int c = 0; c < n; c++) {
                int pos = r * n + c;
                Bits b = 1ULL << pos;
                mask[board[r][c]] |= b;
                ++count[board[r][c]];
                if (r) adj[pos] |= b >> n;
                if (r + 1 < m) adj[pos] |= b << n;
                if (c) adj[pos] |= b >> 1;
                if (c + 1 < n) adj[pos] |= b << 1;
            }
        if (count[word[0]] > count[word.back()]) reverse(word.begin(), word.end());
        for (char c : word)
            if (--count[c] < 0) return false;
        auto visit = [&](auto&& self, Bits options, int k, Bits used) -> bool {
            if (k + 1 == word.size()) return options != 0;
            while (options) {
                Bits bit = options & -options;
                options ^= bit;
                Bits next = adj[__builtin_ctzll(bit)] & mask[word[k + 1]] & ~used;
                if (next && self(self, next, k + 1, used | bit)) return true;
            }
            return false;
        };
        return visit(visit, mask[word[0]], 0, 0);
    }
};
