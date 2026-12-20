class Solution {
    public boolean isValid(String s) {
        if (s.length() % 2 != 0)
            return false;
        char[] stack = new char[s.length() / 2 + 1];
        int top = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '(' || c == '[' || c == '{') {
                if (top >= s.length() - i)
                    return false;
                stack[top++] = c == '(' ? ')' : c == '[' ? ']' : '}';
            } else if (top == 0 || stack[--top] != c)
                return false;
        }
        return top == 0;
    }
}
