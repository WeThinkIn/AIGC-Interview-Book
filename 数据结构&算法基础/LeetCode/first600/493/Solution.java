class Solution {
    private int solve(int[] a, int[] tmp, int l, int r) {
        if (r - l < 2) return 0;
        int mid = (l + r) / 2;
        int count = solve(a, tmp, l, mid) + solve(a, tmp, mid, r);
        for (int i = l, j = mid; i < mid; i++) {
            while (j < r && (long) a[i] > 2 * (long) a[j])
                j++;
            count += j - mid;
        }
        int i = l, j = mid;
        for (int p = l; p < r; p++)
            tmp[p] = (j == r || (i < mid && a[i] <= a[j])) ? a[i++] : a[j++];
        System.arraycopy(tmp, l, a, l, r - l);
        return count;
    }
    public int reversePairs(int[] nums) {
        return solve(nums, new int[nums.length], 0, nums.length);
    }
}
