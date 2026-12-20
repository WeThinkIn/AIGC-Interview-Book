class Solution {
    public int findMaxConsecutiveOnes(int[] nums) {
        int last = -1, left = 0, best = 0;
        for (int i = 0; i < nums.length; i++) {
            if (nums[i] == 0) {
                left = last + 1;
                last = i;
            }
            best = Math.max(best, i - left + 1);
        }
        return best;
    }
}
