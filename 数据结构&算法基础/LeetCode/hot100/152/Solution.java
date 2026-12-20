class Solution {
    public int maxProduct(int[] nums) {
        int low = 1, high = 1, best = Integer.MIN_VALUE;
        for (int x : nums) {
            int u = low * x, v = high * x;
            low = Math.min(x, Math.min(u, v));
            high = Math.max(x, Math.max(u, v));
            best = Math.max(best, high);
        }
        return best;
    }
}
