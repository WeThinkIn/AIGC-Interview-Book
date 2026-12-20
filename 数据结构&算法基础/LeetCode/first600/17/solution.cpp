class Solution {
public:
    vector<string> letterCombinations(string digits) {
        vector<string> out;
        if (digits.empty()) return out;
        static const string letters[] = {"",    "",    "abc",  "def", "ghi",
                                         "jkl", "mno", "pqrs", "tuv", "wxyz"};
        string word = digits;
        auto dfs = [&](auto&& self, int i) -> void {
            if (i == digits.size()) {
                out.push_back(word);
                return;
            }
            for (char c : letters[digits[i] - '0']) {
                word[i] = c;
                self(self, i + 1);
            }
        };
        dfs(dfs, 0);
        return out;
    }
};
