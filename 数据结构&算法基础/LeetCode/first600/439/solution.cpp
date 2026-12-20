class Solution {
public:
    string parseTernary(string expression) {
        string st;
        for (int i = (int)expression.size() - 1; i >= 0; i--) {
            char c = expression[i];
            if (c == ':') continue;
            if (c == '?') {
                char a = st.back();
                st.pop_back();
                char b = st.back();
                st.back() = expression[--i] == 'T' ? a : b;
            } else
                st.push_back(c);
        }
        return st;
    }
};
