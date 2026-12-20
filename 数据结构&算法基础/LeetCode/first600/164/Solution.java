class Solution {
    public int maximumGap(int[] nums) {
        int n = nums.length;
        if (n < 2)
            return 0;
        int low = nums[0], high = nums[0];
        for (int v : nums) {
            low = Math.min(low, v);
            high = Math.max(high, v);
        }
        if (low == high)
            return 0;
        int width = (high - low - 1) / (n - 1) + 1, count = (high - low) / width + 1;
        int[] lo = new int[count], hi = new int[count];
        Arrays.fill(lo, Integer.MAX_VALUE);
        Arrays.fill(hi, Integer.MIN_VALUE);
        for (int x : nums) {
            int k = (x - low) / width;
            lo[k] = Math.min(lo[k], x);
            hi[k] = Math.max(hi[k], x);
        }
        int best = 0, prev = low;
        for (int i = 0; i < count; i++)
            if (lo[i] != Integer.MAX_VALUE) {
                best = Math.max(best, lo[i] - prev);
                prev = hi[i];
            }
        return best;
    }
}
