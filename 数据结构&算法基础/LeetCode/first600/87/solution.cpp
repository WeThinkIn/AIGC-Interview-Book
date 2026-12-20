class Solution {
public:
    bool isScramble(string s1, string s2) {
        int n = s1.size();
        if (s1 == s2) return true;
        vector<int8_t> memo(n * n * (n + 1), -1);
        auto dfs = [&](auto&& self, int i, int j, int len) -> bool {
            auto& ans = memo[(i * n + j) * (n + 1) + len];
            if (ans != -1) return ans;
            if (s1.compare(i, len, s2, j, len) == 0) {
                ans = 1;
                return true;
            }
            int diff[26] = {};
            for (int k = 0; k < len; k++) {
                ++diff[s1[i + k] - 'a'];
                --diff[s2[j + k] - 'a'];
            }
            for (int x : diff)
                if (x) {
                    ans = 0;
                    return false;
                }
            for (int k = 1; k < len; k++)
                if ((self(self, i, j, k) && self(self, i + k, j + k, len - k)) ||
                    (self(self, i, j + len - k, k) && self(self, i + k, j, len - k))) {
                    ans = 1;
                    return true;
                }
            ans = 0;
            return false;
        };
        return dfs(dfs, 0, 0, n);
    }
};
