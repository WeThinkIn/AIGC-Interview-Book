class Solution {
    public List<Integer> findDuplicates(int[] nums) {
        List<Integer> ans = new ArrayList<>();
        for (int v : nums) {
            int x = Math.abs(v);
            if (nums[x - 1] < 0)
                ans.add(x);
            else
                nums[x - 1] *= -1;
        }
        for (int i = 0; i < nums.length; i++)
            nums[i] = Math.abs(nums[i]);
        return ans;
    }
}
