class Solution {
public:
    vector<vector<int>> reconstructQueue(vector<vector<int>>& people) {
        sort(people.begin(), people.end(),
             [](auto& a, auto& b) { return a[0] != b[0] ? a[0] < b[0] : a[1] > b[1]; });
        int n = people.size(), top = 1;
        while (top <= n / 2)
            top *= 2;
        vector<int> bit(n + 1);
        for (int i = 1; i <= n; i++)
            bit[i] = i & -i;
        vector<vector<int>> ans(n);
        for (auto& p : people) {
            int k = p[1], pos = 0;
            for (int d = top; d; d >>= 1)
                if (pos + d <= n && bit[pos + d] <= k) {
                    pos += d;
                    k -= bit[pos];
                }
            ans[pos] = p;
            for (int i = pos + 1; i <= n; i += i & -i)
                bit[i]--;
        }
        return ans;
    }
};
