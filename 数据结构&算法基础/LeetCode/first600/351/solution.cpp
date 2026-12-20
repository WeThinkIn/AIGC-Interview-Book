class Solution {
public:
    int numberOfPatterns(int m, int n) {
        int memo[512][9] = {};
        auto dfs = [&](auto&& self, int mask, int u, int len) -> int {
            if (len == n) return 1;
            int& ans = memo[mask][u];
            if (ans) return ans - 1;
            int total = len >= m;
            for (int v = 0; v < 9; v++) {
                if (mask >> v & 1) continue;
                int r = u / 3 + v / 3, c = u % 3 + v % 3;
                if (!(r % 2) && !(c % 2) && !(mask >> (r / 2 * 3 + c / 2) & 1)) continue;
                total += self(self, mask | (1 << v), v, len + 1);
            }
            ans = total + 1;
            return total;
        };
        int ans = 0;
        for (int i = 0; i < 9; i++)
            ans += dfs(dfs, 1 << i, i, 1);
        return ans;
    }
};
