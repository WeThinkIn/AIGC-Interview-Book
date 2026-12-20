class Solution {
    public String parseTernary(String expression) {
        char[] st = new char[expression.length()];
        int k = 0;
        for (int i = expression.length() - 1; i >= 0; i--) {
            char c = expression.charAt(i);
            if (c == ':') continue;
            if (c == '?') {
                char a = st[--k], b = st[k - 1];
                st[k - 1] = expression.charAt(--i) == 'T' ? a : b;
            } else
                st[k++] = c;
        }
        return String.valueOf(st[0]);
    }
}
