class Solution {
    public int rob(int[] nums) {
        int gain = 0, best = 0;
        for (int x : nums) {
            gain = Math.max(0, x - gain);
            best += gain;
        }
        return best;
    }
}
