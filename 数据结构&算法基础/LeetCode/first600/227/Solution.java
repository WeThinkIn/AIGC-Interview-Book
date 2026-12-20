class Solution {
    public int calculate(String s) {
        long total = 0, term = 0, value = 0;
        char op = '+';
        for (int i = 0; i <= s.length(); i++) {
            char c = i == s.length() ? '+' : s.charAt(i);
            if (c == ' ') continue;
            if (c >= '0' && c <= '9') {
                value = value * 10 + c - '0';
                continue;
            }
            if (op == '+' || op == '-') {
                total += term;
                term = op == '+' ? value : -value;
            } else if (op == '*')
                term *= value;
            else
                term /= value;
            value = 0;
            op = c;
        }
        return (int) (total + term);
    }
}
