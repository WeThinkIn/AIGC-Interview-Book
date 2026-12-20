class Solution {
    public double[] medianSlidingWindow(int[] nums, int k) {
        Comparator<Integer> cmp = (a,
            b) -> nums[a] == nums[b] ? Integer.compare(a, b) : Integer.compare(nums[a], nums[b]);
        TreeSet<Integer> lo = new TreeSet<>(cmp), hi = new TreeSet<>(cmp);
        double[] out = new double[nums.length - k + 1];
        for (int i = 0; i < nums.length; i++) {
            if (lo.isEmpty() || cmp.compare(i, lo.last()) <= 0)
                lo.add(i);
            else
                hi.add(i);
            if (i >= k && !lo.remove(i - k)) hi.remove(i - k);
            while (lo.size() > hi.size() + 1)
                hi.add(lo.pollLast());
            while (lo.size() < hi.size())
                lo.add(hi.pollFirst());
            if (i >= k - 1) {
                double a = nums[lo.last()];
                out[i - k + 1] = k % 2 == 1 ? a : (a + nums[hi.first()]) / 2;
            }
        }
        return out;
    }
}
