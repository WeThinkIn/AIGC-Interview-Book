class Solution {
public:
    vector<string> letterCombinations(string digits) {
        if (digits.empty()) return {};
        static const string letters[] = {"",    "",    "abc",  "def", "ghi",
                                         "jkl", "mno", "pqrs", "tuv", "wxyz"};
        int count = 1;
        for (char c : digits)
            count *= letters[c - '0'].size();
        vector<string> out;
        out.reserve(count);
        string s = digits;
        for (int code = 0; code < count; ++code) {
            int x = code;
            for (int i = int(digits.size()) - 1; i >= 0; i--) {
                const string& choices = letters[digits[i] - '0'];
                s[i] = choices[x % choices.size()];
                x /= choices.size();
            }
            out.push_back(s);
        }
        return out;
    }
};
