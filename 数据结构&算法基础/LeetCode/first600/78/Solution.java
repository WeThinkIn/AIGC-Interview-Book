class Solution {
    public List<List<Integer>> subsets(int[] nums) {
        List<List<Integer>> ans = new ArrayList<>(1 << nums.length);
        ans.add(new ArrayList<>());
        for (int x : nums) {
            int k = ans.size();
            for (int i = 0; i < k; i++) {
                List<Integer> row = new ArrayList<>(ans.get(i));
                row.add(x);
                ans.add(row);
            }
        }
        return ans;
    }
}
