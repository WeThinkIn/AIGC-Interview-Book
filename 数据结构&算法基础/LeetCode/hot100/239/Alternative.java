class Solution {
    public int[] maxSlidingWindow(int[] nums, int k) {
        int n = nums.length;
        int[] prefix = new int[n], suffix = new int[n], ans = new int[n - k + 1];
        for (int i = 0; i < n; i++) {
            prefix[i] = i % k == 0 ? nums[i] : Math.max(prefix[i - 1], nums[i]);
            int h = n - 1 - i;
            suffix[h] =
                (h == n - 1 || (h + 1) % k == 0) ? nums[h] : Math.max(suffix[h + 1], nums[h]);
        }
        for (int i = 0; i + k <= n; i++)
            ans[i] = Math.max(suffix[i], prefix[i + k - 1]);
        return ans;
    }
}
