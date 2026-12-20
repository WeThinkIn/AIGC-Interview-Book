class Solution {
    public int rob(int[] nums) {
        int n = nums.length;
        if (n == 1) return nums[0];
        int ans = 0;
        for (int start = 0; start <= 1; start++) {
            int prev = 0, best = 0;
            for (int i = start; i < n - 1 + start; i++) {
                int cur = Math.max(best, prev + nums[i]);
                prev = best;
                best = cur;
            }
            ans = Math.max(ans, best);
        }
        return ans;
    }
}
