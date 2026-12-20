class Solution {
public:
    vector<string> findStrobogrammatic(int n) {
        vector<string> out;
        string s(n, '0');
        auto dfs = [&](auto&& self, int i, int j) -> void {
            if (i > j) {
                out.push_back(s);
                return;
            }
            for (int k = 0; k < 5; k++) {
                char a = "01689"[k], b = "01986"[k];
                if ((i == 0 && n > 1 && a == '0') || (i == j && a != b)) continue;
                s[i] = a;
                s[j] = b;
                self(self, i + 1, j - 1);
            }
        };
        dfs(dfs, 0, n - 1);
        return out;
    }
};
