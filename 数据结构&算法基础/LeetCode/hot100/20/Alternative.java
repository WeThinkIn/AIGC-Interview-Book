class Solution {
    public boolean isValid(String s) {
        int n = s.length();
        if (n % 2 != 0) return false;
        Deque<Character> open = new ArrayDeque<>();
        for (int i = 0; i < n; ++i) {
            char c = s.charAt(i);
            if (c == '(' || c == '[' || c == '{')
                open.push(c);
            else {
                char expected = c == ')' ? '(' : c == ']' ? '[' : '{';
                if (open.isEmpty() || open.pop() != expected) return false;
            }
            if (open.size() > n - i - 1) return false;
        }
        return open.isEmpty();
    }
}
