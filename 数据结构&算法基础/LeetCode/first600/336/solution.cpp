class Solution {
public:
    vector<vector<int>> palindromePairs(vector<string>& words) {
        struct Vertex {
            int edge = 0, sibling = 0, terminal = -1, pal = -1;
            char ch = 0;
        };
        int cap = 1;
        for (auto& w : words)
            cap += w.size();
        vector<Vertex> trie(1);
        trie.reserve(cap);
        vector<pair<int, int>> matches;
        vector<vector<char>> suffix(words.size());
        auto child = [&](int u, char c) {
            int v = trie[u].edge;
            while (v && trie[v].ch != c)
                v = trie[v].sibling;
            return v;
        };
        for (int j = 0; j < words.size(); j++) {
            auto& w = words[j];
            int n = w.size();
            vector<char> pre(n + 1);
            auto& suf = suffix[j];
            suf.resize(n + 1);
            vector<int> rad(2 * n + 1);
            int center = 0, right = 0;
            for (int i = 0; i <= 2 * n; i++) {
                int r = i < right ? min(right - i, rad[2 * center - i]) : 0;
                while (i - r > 0 && i + r < 2 * n &&
                       (((i - r - 1) & 1) == 0 || w[(i - r - 1) / 2] == w[(i + r + 1) / 2]))
                    r++;
                rad[i] = r;
                if (i + r > right) {
                    right = i + r;
                    center = i;
                }
                if (i == r) pre[(i + r) / 2] = 1;
                if (i + r == 2 * n) suf[(i - r) / 2] = 1;
            }
            int u = 0;
            for (int k = n; k >= 0; k--) {
                if (pre[k]) {
                    matches.emplace_back(j, trie[u].pal);
                    trie[u].pal = matches.size() - 1;
                }
                if (!k) break;
                char c = w[k - 1];
                int v = child(u, c);
                if (!v) {
                    v = trie.size();
                    trie.emplace_back();
                    trie[v].sibling = trie[u].edge;
                    trie[v].ch = c;
                    trie[u].edge = v;
                }
                u = v;
            }
            trie[u].terminal = j;
        }
        vector<vector<int>> out;
        for (int i = 0; i < words.size(); i++) {
            int u = 0;
            auto& w = words[i];
            for (int k = 0; k < w.size(); k++) {
                int v = trie[u].terminal;
                if (v >= 0 && suffix[i][k]) out.push_back({i, v});
                u = child(u, w[k]);
                if (!u) break;
            }
            if (!u && !w.empty()) continue;
            for (int p = trie[u].pal; p >= 0; p = matches[p].second)
                if (matches[p].first != i) out.push_back({i, matches[p].first});
        }
        return out;
    }
};
