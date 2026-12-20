class Solution {
public:
    int evalRPN(vector<string>& tokens) {
        vector<int> stack;
        stack.reserve(tokens.size());
        for (auto& s : tokens) {
            if (s.size() > 1 || isdigit(s[0]))
                stack.push_back(stoi(s));
            else {
                int b = stack.back();
                stack.pop_back();
                int& a = stack.back();
                switch (s[0]) {
                    case '+':
                        a += b;
                        break;
                    case '-':
                        a -= b;
                        break;
                    case '*':
                        a *= b;
                        break;
                    default:
                        a /= b;
                }
            }
        }
        return stack.back();
    }
};
