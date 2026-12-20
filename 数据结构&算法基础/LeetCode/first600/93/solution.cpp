class Solution {
public:
    vector<string> restoreIpAddresses(string s) {
        vector<string> out;
        string cur;
        int n = s.size();
        auto visit = [&](auto&& self, int i, int left) -> void {
            if (n - i < left || n - i > 3 * left) return;
            if (!left) {
                out.push_back(cur);
                return;
            }
            int val = 0, k = cur.size();
            if (k) cur += '.';
            for (int j = i; j < n && j < i + 3; j++) {
                val = val * 10 + s[j] - '0';
                if (val > 255) break;
                cur += s[j];
                self(self, j + 1, left - 1);
                if (!val) break;
            }
            cur.resize(k);
        };
        visit(visit, 0, 4);
        return out;
    }
};
