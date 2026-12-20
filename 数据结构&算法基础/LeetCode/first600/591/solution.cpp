class Solution {
public:
    bool isValid(string code) {
        vector<string_view> stack;
        string_view s = code;
        int i = 0, n = s.size();
        if (!n) return false;
        while (i < n) {
            if (i > 0 && stack.empty()) return false;
            if (s[i] != '<') {
                if (stack.empty()) return false;
                i++;
                continue;
            }
            if (s.substr(i, 9) == "<![CDATA[") {
                if (stack.empty()) return false;
                auto end = s.find("]]>", i + 9);
                if (end == string_view::npos) return false;
                i = end + 3;
                continue;
            }
            i++;
            bool close = i < n && s[i] == '/';
            if (close) i++;
            int start = i;
            while (i < n && s[i] >= 'A' && s[i] <= 'Z')
                ++i;
            if (i == n || s[i] != '>' || i == start || i - start > 9) return false;
            auto name = s.substr(start, i - start);
            if (close) {
                if (stack.empty() || stack.back() != name) return false;
                stack.pop_back();
            } else
                stack.push_back(name);
            i++;
        }
        return stack.empty();
    }
};
