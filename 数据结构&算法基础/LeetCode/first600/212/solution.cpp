class Solution {
public:
    vector<string> findWords(vector<vector<char>>& board, vector<string>& words) {
        struct Trie {
            int child[26] = {}, remaining = 0, id = -1;
        };
        vector<Trie> trie(1);
        for (int i = 0; i < words.size(); i++) {
            int u = 0;
            for (char c : words[i]) {
                int k = c - 'a';
                if (!trie[u].child[k]) {
                    trie[u].child[k] = trie.size();
                    trie.emplace_back();
                }
                u = trie[u].child[k];
                trie[u].remaining++;
            }
            trie[u].id = i;
        }
        vector<string> out;
        int m = board.size(), n = board[0].size();
        auto dfs = [&](auto&& self, int i, int j, int parent) -> int {
            if (i < 0 || j < 0 || i >= m || j >= n || board[i][j] == '#') return 0;
            char c = board[i][j];
            int u = trie[parent].child[c - 'a'];
            if (!u || !trie[u].remaining) return 0;
            int count = 0;
            if (trie[u].id != -1) {
                out.push_back(words[trie[u].id]);
                trie[u].id = -1;
                count++;
            }
            board[i][j] = '#';
            count += self(self, i - 1, j, u);
            count += self(self, i + 1, j, u);
            count += self(self, i, j - 1, u);
            count += self(self, i, j + 1, u);
            board[i][j] = c;
            trie[u].remaining -= count;
            return count;
        };
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                dfs(dfs, i, j, 0);
        return out;
    }
};
