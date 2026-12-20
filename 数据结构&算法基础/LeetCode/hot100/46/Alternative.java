class Solution {
    private void fill(int[] nums, int remaining, List<Integer> path, List<List<Integer>> result) {
        if (remaining == 0) {
            result.add(new ArrayList<>(path));
            return;
        }
        for (int b = remaining; b != 0; b &= b - 1) {
            int bit = b & -b;
            path.add(nums[Integer.numberOfTrailingZeros(bit)]);
            fill(nums, remaining ^ bit, path, result);
            path.remove(path.size() - 1);
        }
    }
    public List<List<Integer>> permute(int[] nums) {
        List<List<Integer>> result = new ArrayList<>();
        fill(nums, (1 << nums.length) - 1, new ArrayList<>(nums.length), result);
        return result;
    }
}
