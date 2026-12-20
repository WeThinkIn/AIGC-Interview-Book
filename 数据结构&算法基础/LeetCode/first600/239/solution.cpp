class Solution {
public:
    vector<int> maxSlidingWindow(vector<int>& nums, int k) {
        int n = nums.size(), l = 0, r = 0;
        vector<int> out(n + 1 - k), q(n);
        for (int i = 0; i < n; i++) {
            if (l < r && q[l] <= i - k) l++;
            while (l < r && nums[q[r - 1]] <= nums[i]) r--;
            q[r++] = i;
            if (i + 1 >= k) out[i + 1 - k] = nums[q[l]];
        }
        return out;
    }
};
