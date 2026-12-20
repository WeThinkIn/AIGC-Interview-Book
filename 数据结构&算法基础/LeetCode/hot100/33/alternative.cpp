class Solution {
public:
    int search(vector<int>& nums, int target) {
        int n = nums.size(), left = 0, right = n - 1;
        while (left < right) {
            int m = (left + right) / 2;
            if (nums[m] > nums[n - 1])
                left = m + 1;
            else
                right = m;
        }
        if (target <= nums[n - 1])
            right = n;
        else {
            right = left;
            left = 0;
        }
        while (left < right) {
            int m = (left + right) / 2;
            if (nums[m] == target) return m;
            if (nums[m] < target)
                left = m + 1;
            else
                right = m;
        }
        return -1;
    }
};
