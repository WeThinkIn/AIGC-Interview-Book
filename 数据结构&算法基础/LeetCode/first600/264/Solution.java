class Solution {
    public int nthUglyNumber(int n) {
        long[] a = new long[n];
        a[0] = 1;
        int i = 0, j = 0, k = 0;
        for (int p = 1; p < n; p++) {
            long x = Math.min(a[i] * 2, Math.min(a[j] * 3, a[k] * 5));
            a[p] = x;
            if (a[i] * 2 == x) i++;
            if (a[j] * 3 == x) j++;
            if (a[k] * 5 == x) k++;
        }
        return (int) a[n - 1];
    }
}
