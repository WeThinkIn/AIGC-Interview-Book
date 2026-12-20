class Solution {
    public boolean canPartition(int[] nums) {
        int sum = 0;
        for (int x : nums)
            sum += x;
        if (sum % 2 != 0) return false;
        int target = sum / 2, hi = 0;
        boolean[] possible = new boolean[target + 1];
        possible[0] = true;
        for (int x : nums) {
            if (x > target) return false;
            hi = Math.min(target, hi + x);
            for (int i = hi; i >= x; --i)
                possible[i] |= possible[i - x];
            if (possible[target]) return true;
        }
        return false;
    }
}
