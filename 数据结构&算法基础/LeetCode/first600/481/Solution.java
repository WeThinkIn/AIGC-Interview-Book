class Solution {
    public int magicalString(int n) {
        if (n <= 3) return n == 0 ? 0 : 1;
        char[] a = new char[n + 1];
        a[0] = 1;
        a[1] = a[2] = 2;
        int x = 1, i = 2, end = 3, ans = 1;
        while (end < n) {
            int len = a[i++];
            for (int t = 0; t < len && end < n; t++) {
                a[end++] = (char) x;
                if (x == 1) ans++;
            }
            x = 3 - x;
        }
        return ans;
    }
}
