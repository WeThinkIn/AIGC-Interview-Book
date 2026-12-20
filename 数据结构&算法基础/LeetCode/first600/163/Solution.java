class Solution {
    public List<List<Integer>> findMissingRanges(int[] nums, int lower, int upper) {
        List<List<Integer>> ans = new ArrayList<>();
        long start = lower;
        for (int x : nums) {
            if (start < x) ans.add(Arrays.asList((int) start, x - 1));
            start = (long) x + 1;
        }
        if (start <= upper) ans.add(Arrays.asList((int) start, upper));
        return ans;
    }
}
