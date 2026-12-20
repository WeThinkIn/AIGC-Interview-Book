class Solution {
    public int maxSubArray(int[] nums) {
        int best = nums[0], least = 0, prefix = 0;
        for (int x : nums) {
            prefix += x;
            best = Math.max(best, prefix - least);
            least = Math.min(least, prefix);
        }
        return best;
    }
}
