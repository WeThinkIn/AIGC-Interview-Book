class Solution {
public:
    int firstMissingPositive(vector<int>& nums) {
        int left = 0, right = nums.size();
        while (left < right) {
            int x = nums[left];
            if (x == left + 1)
                ++left;
            else if (x <= left || x > right || nums[x - 1] == x)
                nums[left] = nums[--right];
            else
                swap(nums[left], nums[x - 1]);
        }
        return left + 1;
    }
};
