class Solution {
    private String add(String a, String b) {
        StringBuilder t = new StringBuilder();
        int carry = 0, i = a.length(), j = b.length();
        while (i > 0 || j > 0 || carry > 0) {
            if (i > 0) carry += a.charAt(--i) - '0';
            if (j > 0) carry += b.charAt(--j) - '0';
            t.append((char) ('0' + carry % 10));
            carry /= 10;
        }
        return t.reverse().toString();
    }
    public boolean isAdditiveNumber(String num) {
        int n = num.length();
        for (int i = 1; i <= n / 2; i++) {
            if (i > 1 && num.charAt(0) == '0') break;
            for (int j = i + 1; j + Math.max(i, j - i) <= n; j++) {
                if (j > i + 1 && num.charAt(i) == '0') break;
                String a = num.substring(0, i), b = num.substring(i, j);
                int k = j;
                while (k < n) {
                    String c = add(a, b);
                    if (!num.startsWith(c, k)) break;
                    k += c.length();
                    a = b;
                    b = c;
                }
                if (k == n) return true;
            }
        }
        return false;
    }
}
