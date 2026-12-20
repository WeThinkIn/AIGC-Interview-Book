class Solution {
    public boolean containsNearbyAlmostDuplicate(int[] nums, int indexDiff, int valueDiff) {
        long w = (long) valueDiff + 1, base = Integer.MIN_VALUE;
        Map<Long, Long> buckets = new HashMap<>();
        for (int i = 0; i < nums.length; i++) {
            if (i > indexDiff) buckets.remove((nums[i - indexDiff - 1] - base) / w);
            long x = nums[i], b = (x - base) / w;
            for (long v = b - 1; v <= b + 1; v++) {
                Long y = buckets.get(v);
                if (y != null && Math.abs(y - x) < w) return true;
            }
            buckets.put(b, x);
        }
        return false;
    }
}
