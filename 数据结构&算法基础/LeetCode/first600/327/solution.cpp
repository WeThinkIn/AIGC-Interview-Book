class Solution {
    int solve(vector<long long>& s, vector<long long>& tmp, int l, int r, int lo, int hi) {
        if (r - l <= 1) return 0;
        int mid = l + (r - l) / 2;
        int ans = solve(s, tmp, l, mid, lo, hi) + solve(s, tmp, mid, r, lo, hi);
        int a = mid, b = mid;
        for (int i = l; i < mid; i++) {
            while (a < r && s[a] - s[i] < lo)
                a++;
            while (b < r && s[b] - s[i] <= hi)
                b++;
            ans += b - a;
        }
        int i = l, j = mid;
        for (int k = l; k < r; k++)
            tmp[k] = (j == r || (i < mid && s[i] <= s[j])) ? s[i++] : s[j++];
        copy(tmp.begin() + l, tmp.begin() + r, s.begin() + l);
        return ans;
    }

public:
    int countRangeSum(vector<int>& nums, int lower, int upper) {
        int n = nums.size();
        vector<long long> s(n + 1), tmp(n + 1);
        for (int i = 0; i < n; i++)
            s[i + 1] = s[i] + nums[i];
        return solve(s, tmp, 0, n + 1, lower, upper);
    }
};
