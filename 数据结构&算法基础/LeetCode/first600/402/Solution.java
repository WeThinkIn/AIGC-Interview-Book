class Solution {
    public String removeKdigits(String num, int k) {
        char[] a = num.toCharArray();
        int len = 0;
        for (char c : a) {
            while (k > 0 && len > 0 && a[len - 1] > c) {
                --k;
                --len;
            }
            a[len++] = c;
        }
        len -= k;
        int start = 0;
        while (start < len && a[start] == '0')
            ++start;
        return start == len ? "0" : new String(a, start, len - start);
    }
}
