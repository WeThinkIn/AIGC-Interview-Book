class Solution {
public:
    vector<vector<string>> partition(string s) {
        int n = s.size();
        vector<vector<int>> ends(n);
        for (int center = 0; center < n; center++)
            for (int k = 0; k <= 1; k++) {
                for (int i = center, j = center + k; i >= 0 && j < n && s[i] == s[j]; --i, ++j)
                    ends[i].push_back(j + 1);
            }
        vector<vector<string>> out;
        vector<string> path;
        auto split = [&](auto&& self, int i) -> void {
            if (i == n) {
                out.push_back(path);
                return;
            }
            for (int end : ends[i]) {
                path.emplace_back(s, i, end - i);
                self(self, end);
                path.pop_back();
            }
        };
        split(split, 0);
        return out;
    }
};
