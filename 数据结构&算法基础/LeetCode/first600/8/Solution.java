class Solution {
    public int myAtoi(String s) {
        int n = s.length(), i = 0;
        while (i < n && s.charAt(i) == ' ') i++;
        boolean neg = i < n && s.charAt(i) == '-';
        if (i < n && (s.charAt(i) == '-' || s.charAt(i) == '+'))
            i++;
        int v = 0, limit = neg ? Integer.MIN_VALUE : -Integer.MAX_VALUE;
        while (i < n && s.charAt(i) >= '0' && s.charAt(i) <= '9') {
            int digit = s.charAt(i) - '0';
            if (v < limit / 10 || v * 10 < limit + digit)
                return neg ? Integer.MIN_VALUE : Integer.MAX_VALUE;
            v = v * 10 - digit;
            i++;
        }
        return neg ? v : -v;
    }
}
