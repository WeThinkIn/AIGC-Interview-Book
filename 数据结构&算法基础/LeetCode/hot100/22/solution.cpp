class Solution {
public:
    vector<string> generateParenthesis(int n) {
        string s(2 * n, ' ');
        vector<string> ans;
        auto dfs = [&](auto&& self, int a, int b) -> void {
            if (b == n) {
                ans.push_back(s);
                return;
            }
            if (a < n) {
                s[a + b] = '(';
                self(self, a + 1, b);
            }
            if (b < a) {
                s[a + b] = ')';
                self(self, a, b + 1);
            }
        };
        dfs(dfs, 0, 0);
        return ans;
    }
};
