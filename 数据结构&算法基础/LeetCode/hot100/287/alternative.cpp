class Solution {
public:
    int findDuplicate(vector<int>& nums) {
        int anchor = 0, fast = nums[0], power = 1, period = 1;
        while (anchor != fast) {
            if (power == period) {
                anchor = fast;
                period = 0;
                power *= 2;
            }
            fast = nums[fast];
            ++period;
        }
        int slow = 0;
        fast = 0;
        while (period-- > 0)
            fast = nums[fast];
        while (slow != fast) {
            slow = nums[slow];
            fast = nums[fast];
        }
        return slow;
    }
};
