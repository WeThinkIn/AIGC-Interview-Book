class Solution {
    public int[] productExceptSelf(int[] nums) {
        int n = nums.length;
        int[] ans = new int[n];
        Arrays.fill(ans, 1);
        int left = 1, right = 1;
        for (int i = 0; i < n; ++i) {
            int j = n - 1 - i;
            ans[i] *= left;
            ans[j] *= right;
            if (i + 1 < n) {
                left *= nums[i];
                right *= nums[j];
            }
        }
        return ans;
    }
}
