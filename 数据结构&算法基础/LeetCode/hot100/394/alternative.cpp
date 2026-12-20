class Solution {
public:
    string decodeString(string s) {
        string out;
        vector<pair<size_t, int>> stack;
        int k = 0;
        for (char c : s) {
            if (c >= '0' && c <= '9')
                k = k * 10 + c - '0';
            else if (c == '[') {
                stack.emplace_back(out.size(), k);
                k = 0;
            } else if (c == ']') {
                auto [start, count] = stack.back();
                stack.pop_back();
                size_t size = out.size() - start;
                while (--count > 0)
                    out.append(out, start, size);
            } else
                out.push_back(c);
        }
        return out;
    }
};
