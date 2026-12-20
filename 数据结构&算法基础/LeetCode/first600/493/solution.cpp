class Solution {
    int solve(vector<int>& a, vector<int>& tmp, int l, int r) {
        if (r - l < 2) return 0;
        int mid = (l + r) / 2;
        int count = solve(a, tmp, l, mid) + solve(a, tmp, mid, r);
        for (int i = l, j = mid; i < mid; i++) {
            while (j < r && (long long)a[i] > 2 * (long long)a[j])
                j++;
            count += j - mid;
        }
        int i = l, j = mid;
        for (int p = l; p < r; p++)
            tmp[p] = (j == r || (i < mid && a[i] <= a[j])) ? a[i++] : a[j++];
        copy(tmp.begin() + l, tmp.begin() + r, a.begin() + l);
        return count;
    }

public:
    int reversePairs(vector<int>& nums) {
        vector<int> tmp(nums.size());
        return solve(nums, tmp, 0, nums.size());
    }
};
