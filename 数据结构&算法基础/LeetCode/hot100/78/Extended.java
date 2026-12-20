class Solution {
    public List<List<Integer>> subsets(int[] nums) {
        int limit = 1 << nums.length;
        List<List<Integer>> result = new ArrayList<>(limit);
        for (int mask = 0; mask < limit; ++mask) {
            List<Integer> row = new ArrayList<>(Integer.bitCount(mask));
            for (int bits = mask; bits != 0; bits &= bits - 1)
                row.add(nums[Integer.numberOfTrailingZeros(bits)]);
            result.add(row);
        }
        return result;
    }
}
