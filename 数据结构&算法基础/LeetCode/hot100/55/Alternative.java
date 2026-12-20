class Solution {
    public boolean canJump(int[] nums) {
        int n = nums.length, far = 0;
        for (int i = 0; i <= far; i++) {
            far = Math.max(far, i + nums[i]);
            if (far >= n - 1) return true;
        }
        return false;
    }
}
