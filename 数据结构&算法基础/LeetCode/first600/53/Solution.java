class Solution {
    public int maxSubArray(int[] nums) {
        int best = nums[0], end = 0;
        for (int x : nums) {
            end = x + Math.max(0, end);
            best = Math.max(best, end);
        }
        return best;
    }
}
