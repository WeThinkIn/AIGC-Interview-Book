class Solution {
    public int findMaxLength(int[] nums) {
        int n = nums.length, sum = n, ans = 0;
        int[] first = new int[2 * n + 1];
        Arrays.fill(first, -2);
        first[n] = -1;
        for (int i = 0; i < n; i++) {
            sum += nums[i] == 0 ? -1 : 1;
            if (first[sum] == -2)
                first[sum] = i;
            else
                ans = Math.max(ans, i - first[sum]);
        }
        return ans;
    }
}
