class Solution {
    public int longestConsecutive(int[] nums) {
        if (nums.length == 0) return 0;
        int low = nums[0], high = low, best = 0;
        for (int x : nums) {
            low = Math.min(low, x);
            high = Math.max(high, x);
        }
        long span = (long) high - low + 1;
        if (span <= 8L * nums.length) {
            byte[] seen = new byte[(int) span];
            for (int x : nums)
                seen[x - low] = 1;
            int run = 0;
            for (byte flag : seen) {
                run = flag != 0 ? run + 1 : 0;
                best = Math.max(best, run);
            }
            return best;
        }
        Set<Integer> present = new HashSet<>(nums.length * 2);
        for (int x : nums)
            present.add(x);
        for (int x : present) {
            if (x != low && present.contains(x - 1)) continue;
            int y = x;
            while (y < high && present.contains(y + 1))
                ++y;
            best = Math.max(best, y - x + 1);
        }
        return best;
    }
}
