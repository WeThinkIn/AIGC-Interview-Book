class Solution {
    private int solve(long[] s, long[] tmp, int l, int r, int lo, int hi) {
        if (r - l <= 1) return 0;
        int mid = l + (r - l) / 2;
        int ans = solve(s, tmp, l, mid, lo, hi) + solve(s, tmp, mid, r, lo, hi);
        int a = mid, b = mid;
        for (int i = l; i < mid; i++) {
            while (a < r && s[a] - s[i] < lo)
                a++;
            while (b < r && s[b] - s[i] <= hi)
                b++;
            ans += b - a;
        }
        int i = l, j = mid;
        for (int k = l; k < r; k++)
            tmp[k] = (j == r || (i < mid && s[i] <= s[j])) ? s[i++] : s[j++];
        System.arraycopy(tmp, l, s, l, r - l);
        return ans;
    }
    public int countRangeSum(int[] nums, int lower, int upper) {
        int n = nums.length;
        long[] s = new long[n + 1];
        for (int i = 0; i < n; i++)
            s[i + 1] = s[i] + nums[i];
        return solve(s, new long[n + 1], 0, n + 1, lower, upper);
    }
}
