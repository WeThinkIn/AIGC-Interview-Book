class Solution {
    public int calculate(String s) {
        Deque<Integer> signs = new ArrayDeque<>();
        signs.push(1);
        int sign = 1;
        long ans = 0;
        for (int i = 0; i < s.length();) {
            char c = s.charAt(i++);
            if (c == ' ') continue;
            if (c == '+' || c == '-')
                sign = signs.peek() * (c == '+' ? 1 : -1);
            else if (c == '(')
                signs.push(sign);
            else if (c == ')')
                signs.pop();
            else {
                long num = c - '0';
                while (i < s.length() && s.charAt(i) >= '0' && s.charAt(i) <= '9')
                    num = num * 10 + s.charAt(i++) - '0';
                ans += sign * num;
            }
        }
        return (int) ans;
    }
}
