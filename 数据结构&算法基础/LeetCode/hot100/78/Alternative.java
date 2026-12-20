class Solution {
    private void extend(int[] nums, int from, ArrayList<Integer> path, List<List<Integer>> out) {
        out.add(new ArrayList<>(path));
        for (int i = from; i < nums.length; i++) {
            path.add(nums[i]);
            extend(nums, i + 1, path, out);
            path.remove(path.size() - 1);
        }
    }
    public List<List<Integer>> subsets(int[] nums) {
        List<List<Integer>> out = new ArrayList<>(1 << nums.length);
        extend(nums, 0, new ArrayList<>(nums.length), out);
        return out;
    }
}
