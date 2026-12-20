class Solution {
    public int[] nextGreaterElements(int[] nums) {
        int n = nums.length;
        int[] ans = new int[n], st = new int[n];
        Arrays.fill(ans, -1);
        int len = 0;
        for (int i = 0; i < 2 * n; i++) {
            int x = nums[i % n];
            while (len > 0 && nums[st[len - 1]] < x)
                ans[st[--len]] = x;
            if (i < n) st[len++] = i;
        }
        return ans;
    }
}
