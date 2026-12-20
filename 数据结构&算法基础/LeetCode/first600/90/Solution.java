class Solution {
    public List<List<Integer>> subsetsWithDup(int[] nums) {
        Arrays.sort(nums);
        List<List<Integer>> out = new ArrayList<>();
        out.add(new ArrayList<>());
        int start = 0;
        for (int i = 0; i < nums.length; i++) {
            int n = out.size();
            for (int j = i > 0 && nums[i] == nums[i - 1] ? start : 0; j < n; j++) {
                List<Integer> row = new ArrayList<>(out.get(j));
                row.add(nums[i]);
                out.add(row);
            }
            start = n;
        }
        return out;
    }
}
