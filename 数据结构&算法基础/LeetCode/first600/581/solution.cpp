class Solution {
public:
    int findUnsortedSubarray(vector<int>& nums) {
        int n = nums.size(), hi = INT_MIN, lo = INT_MAX, left = n, right = -1;
        for (int i = 0; i < n; i++) {
            int j = n - 1 - i;
            hi = max(hi, nums[i]);
            lo = min(lo, nums[j]);
            if (nums[i] < hi) right = i;
            if (nums[j] > lo) left = j;
        }
        return right < 0 ? 0 : right - left + 1;
    }
};
