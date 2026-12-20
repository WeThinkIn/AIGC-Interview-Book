class Solution {
public:
    int minSubArrayLen(int target, vector<int>& nums) {
        int left = 0, sum = 0, best = nums.size() + 1;
        for (int i = 0; i < nums.size(); i++) {
            sum += nums[i];
            while (sum >= target) {
                best = min(best, i - left + 1);
                sum -= nums[left++];
            }
        }
        return best > nums.size() ? 0 : best;
    }
};
