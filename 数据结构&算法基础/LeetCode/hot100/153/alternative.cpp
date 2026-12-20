class Solution {
public:
    int findMin(vector<int>& nums) {
        int first = nums[0], l = 1, r = nums.size() - 1;
        if (first <= nums[r]) return first;
        while (l < r) {
            int mid = (l + r) / 2;
            if (nums[mid] < first)
                r = mid;
            else
                l = mid + 1;
        }
        return nums[l];
    }
};
