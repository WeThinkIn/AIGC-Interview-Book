class Solution {
public:
    vector<string> findAllConcatenatedWordsInADict(vector<string>& words) {
        vector<array<int, 26>> next(1);
        vector<char> end(1);
        for (auto& w : words) {
            int p = 0;
            for (char c : w) {
                int k = c - 'a';
                if (!next[p][k]) {
                    next[p][k] = next.size();
                    next.emplace_back();
                    end.push_back(0);
                }
                p = next[p][k];
            }
            end[p] = 1;
        }
        vector<string> out;
        for (auto& w : words) {
            int n = w.size();
            vector<char> ok(n + 1);
            ok[0] = 1;
            for (int i = 0; i < n && !ok[n]; i++)
                if (ok[i]) {
                    int p = 0;
                    for (int j = i; j < n; j++) {
                        p = next[p][w[j] - 'a'];
                        if (!p) break;
                        if (end[p] && (i || j + 1 < n)) ok[j + 1] = 1;
                    }
                }
            if (n && ok[n]) out.push_back(w);
        }
        return out;
    }
};
