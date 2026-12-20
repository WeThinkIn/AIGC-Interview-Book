class Solution {
public:
    bool wordPatternMatch(string pattern, string s) {
        array<string_view, 26> mapping{};
        unordered_set<string_view> used;
        auto dfs = [&](auto&& self, int i, int j) -> bool {
            if (i == pattern.size()) return j == s.size();
            int end = (int)s.size() - ((int)pattern.size() - i - 1);
            if (j >= end) return false;
            auto& part = mapping[pattern[i] - 'a'];
            if (!part.empty())
                return string_view(s).substr(j, part.size()) == part &&
                       self(self, i + 1, j + part.size());
            for (int k = j + 1; k <= end; k++) {
                string_view t(s.data() + j, k - j);
                if (!used.insert(t).second) continue;
                part = t;
                if (self(self, i + 1, k)) return true;
                part = {};
                used.erase(t);
            }
            return false;
        };
        return dfs(dfs, 0, 0);
    }
};
