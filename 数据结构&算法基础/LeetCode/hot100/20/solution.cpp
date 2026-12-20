class Solution {
public:
    bool isValid(string s) {
        if (s.size() % 2) return false;
        int top = 0;
        for (char c : s) {
            if (c == '(' || c == '[' || c == '{')
                s[top++] = c == '(' ? ')' : c == '[' ? ']' : '}';
            else if (!top || s[--top] != c)
                return false;
        }
        return top == 0;
    }
};
