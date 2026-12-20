class Solution {
    public int nextGreaterElement(int n) {
        char[] a = Integer.toString(n).toCharArray();
        int i = a.length - 2;
        while (i >= 0 && a[i] >= a[i + 1])
            i--;
        if (i < 0) return -1;
        int j = a.length - 1;
        while (a[j] <= a[i])
            j--;
        char tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
        for (int l = i + 1, r = a.length - 1; l < r; l++, r--) {
            tmp = a[l];
            a[l] = a[r];
            a[r] = tmp;
        }
        long x = Long.parseLong(new String(a));
        return x > Integer.MAX_VALUE ? -1 : (int) x;
    }
}
