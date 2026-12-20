class Solution {
    public int arrayNesting(int[] nums) {
        int n = nums.length, ans = 0;
        for (int i = 0; i < n; i++) {
            int j = i, len = 0;
            while (nums[j] < n) {
                int next = nums[j];
                nums[j] += n;
                j = next;
                len++;
            }
            ans = Math.max(ans, len);
        }
        for (int i = 0; i < n; i++)
            nums[i] -= n;
        return ans;
    }
}
