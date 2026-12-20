class Solution {
    private void reverse(char[] a, int l, int r) {
        while (l < r) {
            char c = a[l];
            a[l++] = a[r];
            a[r--] = c;
        }
    }
    public void reverseWords(char[] s) {
        reverse(s, 0, s.length - 1);
        int l = 0;
        for (int r = 0; r <= s.length; r++)
            if (r == s.length || s[r] == ' ') {
                reverse(s, l, r - 1);
                l = r + 1;
            }
    }
}
