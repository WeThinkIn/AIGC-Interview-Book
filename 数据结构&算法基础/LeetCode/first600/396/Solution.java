class Solution {
    public int maxRotateFunction(int[] nums) {
        int n = nums.length;
        long sum = 0, f = 0;
        for (int i = 0; i < n; i++) {
            sum += nums[i];
            f += (long) i * nums[i];
        }
        long ans = f;
        for (int j = n - 1; j > 0; j--) {
            f += sum - (long) n * nums[j];
            ans = Math.max(ans, f);
        }
        return (int) ans;
    }
}
