class Solution {
public:
    bool wordBreak(string s, vector<string>& wordDict) {
        unordered_set<string_view> words;
        int longest = 0;
        for (auto& w : wordDict) {
            words.insert(w);
            longest = max(longest, (int)w.size());
        }
        vector<char> ok(s.size() + 1);
        ok[0] = 1;
        string_view text(s);
        for (int i = 1; i <= s.size(); i++) {
            for (int j = i - 1; j >= max(0, i - longest); j--)
                if (ok[j] && words.count(text.substr(j, i - j))) {
                    ok[i] = 1;
                    break;
                }
        }
        return ok.back();
    }
};
