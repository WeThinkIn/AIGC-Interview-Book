class Solution {
    private int[] pick(int[] a, int count) {
        int[] out = new int[count];
        int discard = a.length - count, len = 0;
        for (int x : a) {
            while (discard > 0 && len > 0 && out[len - 1] < x) {
                --len;
                --discard;
            }
            if (len < count)
                out[len++] = x;
            else
                --discard;
        }
        return out;
    }
    private boolean larger(int[] a, int i, int[] b, int j) {
        while (i < a.length && j < b.length && a[i] == b[j]) {
            i++;
            j++;
        }
        return j == b.length || (i < a.length && a[i] > b[j]);
    }
    public int[] maxNumber(int[] nums1, int[] nums2, int k) {
        int[] ans = new int[k];
        for (int c = Math.max(0, k - nums2.length); c <= Math.min(k, nums1.length); c++) {
            int[] a = pick(nums1, c), b = pick(nums2, k - c), res = new int[k];
            int i = 0, j = 0;
            for (int p = 0; p < k; p++)
                res[p] = larger(a, i, b, j) ? a[i++] : b[j++];
            if (larger(res, 0, ans, 0)) ans = res;
        }
        return ans;
    }
}
