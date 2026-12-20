class Solution {
public:
    vector<string> removeInvalidParentheses(string s) {
        vector<string> out;
        auto dfs = [&](auto&& self, string t, int start, int cut, char open, char close) -> void {
            int balance = 0;
            for (int i = start; i < t.size(); i++) {
                balance += (t[i] == open) - (t[i] == close);
                if (balance >= 0) continue;
                for (int j = cut; j <= i; j++)
                    if (t[j] == close && (j == cut || t[j - 1] != close))
                        self(self, t.substr(0, j) + t.substr(j + 1), i, j, open, close);
                return;
            }
            reverse(t.begin(), t.end());
            if (open == '(')
                self(self, t, 0, 0, ')', '(');
            else
                out.push_back(t);
        };
        dfs(dfs, s, 0, 0, '(', ')');
        return out;
    }
};
