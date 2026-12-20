class Solution {
    private void visit(int[] nums, int start, Integer[] row, List<List<Integer>> result) {
        result.add(Arrays.asList(row));
        for (int i = start; i < nums.length; ++i) {
            Integer[] next = Arrays.copyOf(row, row.length + 1);
            next[row.length] = nums[i];
            visit(nums, i + 1, next, result);
        }
    }

    public List<List<Integer>> subsets(int[] nums) {
        List<List<Integer>> result = new ArrayList<>(1 << nums.length);
        visit(nums, 0, new Integer[0], result);
        return result;
    }
}
