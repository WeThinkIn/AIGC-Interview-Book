class Solution {
public:
    vector<vector<string>> partition(string s) {
        int n = s.size();
        vector<vector<char>> pal(n, vector<char>(n));
        for (int i = n - 1; i >= 0; i--)
            for (int j = i; j < n; j++)
                pal[i][j] = s[i] == s[j] && (j - i < 2 || pal[i + 1][j - 1]);
        vector<vector<string>> out;
        vector<string> path;
        auto dfs = [&](auto&& self, int i) -> void {
            if (i == n) {
                out.push_back(path);
                return;
            }
            for (int j = i; j < n; j++)
                if (pal[i][j]) {
                    path.push_back(s.substr(i, j - i + 1));
                    self(self, j + 1);
                    path.pop_back();
                }
        };
        dfs(dfs, 0);
        return out;
    }
};
