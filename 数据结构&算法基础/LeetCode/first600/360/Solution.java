class Solution {
    public int[] sortTransformedArray(int[] nums, int a, int b, int c) {
        int n = nums.length, l = 0, r = n - 1;
        int[] ans = new int[n];
        for (int j = 0; j < n; j++) {
            int x = nums[l], y = nums[r];
            int u = (a * x + b) * x + c, v = (a * y + b) * y + c;
            boolean takeLeft = a >= 0 ? u >= v : u <= v;
            ans[a >= 0 ? n - 1 - j : j] = takeLeft ? u : v;
            if (takeLeft)
                l++;
            else
                r--;
        }
        return ans;
    }
}
