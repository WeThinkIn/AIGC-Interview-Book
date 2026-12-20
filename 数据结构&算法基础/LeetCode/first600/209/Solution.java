class Solution {
    public int minSubArrayLen(int target, int[] nums) {
        int left = 0, sum = 0, best = nums.length + 1;
        for (int i = 0; i < nums.length; i++) {
            sum += nums[i];
            while (sum >= target) {
                best = Math.min(best, i - left + 1);
                sum -= nums[left++];
            }
        }
        return best > nums.length ? 0 : best;
    }
}
