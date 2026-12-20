class Solution {
    public String fractionAddition(String expression) {
        int a = 0, b = 1, i = 0, n = expression.length();
        while (i < n) {
            int sign = 1;
            if (expression.charAt(i) == '-' || expression.charAt(i) == '+')
                sign = expression.charAt(i++) == '-' ? -1 : 1;
            int x = 0, y = 0;
            while (expression.charAt(i) != '/')
                x = x * 10 + expression.charAt(i++) - '0';
            i++;
            while (i < n && Character.isDigit(expression.charAt(i)))
                y = y * 10 + expression.charAt(i++) - '0';
            a = a * y + sign * x * b;
            b *= y;
            int g = Math.abs(a), d = b;
            while (d != 0) {
                int t = g % d;
                g = d;
                d = t;
            }
            a /= g;
            b /= g;
        }
        return a + "/" + b;
    }
}
