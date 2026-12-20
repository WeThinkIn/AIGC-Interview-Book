class Solution {
public:
    bool isValid(string s) {
        if (s.size() % 2) return false;
        vector<char> open;
        for (int i = 0; i < s.size(); i++) {
            char c = s[i];
            if (c == '(' || c == '[' || c == '{')
                open.push_back(c);
            else {
                char expected = c == ')' ? '(' : c == ']' ? '[' : '{';
                if (open.empty() || open.back() != expected) return false;
                open.pop_back();
            }
            if (open.size() > s.size() - i - 1) return false;
        }
        return open.empty();
    }
};
