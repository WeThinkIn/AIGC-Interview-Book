class Solution {
    public int minMoves(int[] nums) {
        int low = nums[0];
        long s = 0;
        for (int x : nums) {
            low = Math.min(low, x);
            s += x;
        }
        return (int) (s - (long) low * (int) nums.length);
    }
}
