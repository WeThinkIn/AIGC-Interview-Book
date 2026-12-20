class Solution {
    public int numberOfArithmeticSlices(int[] nums) {
        int ans = 0, count = 0;
        for (int i = 2; i < nums.length; i++) {
            count = nums[i] - nums[i - 1] == nums[i - 1] - nums[i - 2] ? count + 1 : 0;
            ans += count;
        }
        return ans;
    }
}
