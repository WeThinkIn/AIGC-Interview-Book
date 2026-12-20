class Solution {
public:
    NestedInteger deserialize(string s) {
        if (s[0] != '[') return NestedInteger(stoi(s));
        vector<NestedInteger> stack;
        for (int i = 0; i < s.size();) {
            char c = s[i++];
            if (c == '[')
                stack.emplace_back();
            else if (c == ']') {
                if (stack.size() == 1) return stack.back();
                stack[stack.size() - 2].add(stack.back());
                stack.pop_back();
            } else if (c != ',') {
                int start = i - 1;
                while (i < s.size() && isdigit(s[i]))
                    i++;
                stack.back().add(NestedInteger(stoi(s.substr(start, i - start))));
            }
        }
        return NestedInteger();
    }
};
