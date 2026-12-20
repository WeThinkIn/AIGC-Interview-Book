class Solution {
public:
    int minTransfers(vector<vector<int>>& transactions) {
        unordered_map<int, int> balance;
        for (auto& e : transactions) {
            balance[e[0]] -= e[2];
            balance[e[1]] += e[2];
        }
        vector<int> a;
        for (auto [_, x] : balance)
            if (x) a.push_back(x);
        int m = a.size(), limit = 1 << m;
        vector<int> sum(limit), groups(limit);
        for (int mask = 1; mask < limit; mask++) {
            int bit = mask & -mask;
            sum[mask] = sum[mask ^ bit] + a[__builtin_ctz(bit)];
            int best = 0;
            for (int r = mask; r; r &= r - 1)
                best = max(best, groups[mask ^ (r & -r)]);
            groups[mask] = best + (sum[mask] == 0);
        }
        return m - groups.back();
    }
};
