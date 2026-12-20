class Solution {
    public int numDecodings(String s) {
        int a = 1, b = 1;
        for (int i = 0; i < s.length(); i++) {
            int ways = s.charAt(i) == '0' ? 0 : b;
            if (i > 0
                && (s.charAt(i - 1) == '1' || (s.charAt(i - 1) == '2' && s.charAt(i) <= '6')))
                ways += a;
            a = b;
            b = ways;
        }
        return b;
    }
}
