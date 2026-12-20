class Solution {
    public int findUnsortedSubarray(int[] nums) {
        int n = nums.length, hi = Integer.MIN_VALUE, lo = Integer.MAX_VALUE, left = n, right = -1;
        for (int i = 0; i < n; i++) {
            int j = n - 1 - i;
            hi = Math.max(hi, nums[i]);
            lo = Math.min(lo, nums[j]);
            if (nums[i] < hi) right = i;
            if (nums[j] > lo) left = j;
        }
        return right < 0 ? 0 : right - left + 1;
    }
}
