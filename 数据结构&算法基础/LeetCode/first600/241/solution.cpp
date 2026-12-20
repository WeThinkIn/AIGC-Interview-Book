class Solution {
public:
    vector<int> diffWaysToCompute(string expression) {
        int n = expression.size();
        vector<vector<vector<int>>> memo(n, vector<vector<int>>(n));
        auto solve = [&](auto&& self, int l, int r) -> const vector<int>& {
            auto& out = memo[l][r];
            if (!out.empty()) return out;
            for (int i = l; i <= r; i++) {
                char c = expression[i];
                if (isdigit(c)) continue;
                const auto& a = self(self, l, i - 1);
                const auto& b = self(self, i + 1, r);
                for (int x : a)
                    for (int y : b)
                        out.push_back(c == '+' ? x + y : c == '-' ? x - y : x * y);
            }
            if (out.empty()) out.push_back(stoi(expression.substr(l, r - l + 1)));
            return out;
        };
        return solve(solve, 0, n - 1);
    }
};
