class Solution {
    string shrink(string s) {
        for (int i = 0; i < s.size();) {
            int j = i + 1;
            while (j < s.size() && s[j] == s[i])
                j++;
            if (j - i >= 3) {
                s.erase(i, j - i);
                i = 0;
            } else
                i = j;
        }
        return s;
    }

public:
    int findMinStep(string board, string hand) {
        sort(hand.begin(), hand.end());
        unordered_map<string, int> memo;
        auto dfs = [&](auto&& self, const string& s, const string& h) -> int {
            if (s.empty()) return 0;
            if (h.empty()) return 6;
            string key = s + "|" + h;
            auto it = memo.find(key);
            if (it != memo.end()) return it->second;
            int best = 6;
            for (int j = 0; j < h.size(); j++) {
                char c = h[j];
                if (j && c == h[j - 1]) continue;
                string rest = h.substr(0, j) + h.substr(j + 1);
                for (int i = 0; i < s.size(); i++) {
                    if (i && s[i - 1] == c) continue;
                    if (s[i] != c && (!i || s[i - 1] != s[i])) continue;
                    string t = s.substr(0, i) + c + s.substr(i);
                    best = min(best, 1 + self(self, shrink(t), rest));
                }
            }
            return memo[key] = best;
        };
        int res = dfs(dfs, board, hand);
        return res <= hand.size() ? res : -1;
    }
};
