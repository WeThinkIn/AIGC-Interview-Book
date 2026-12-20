class Solution {
public:
    vector<string> findWords(vector<string>& words) {
        const string row = "12210111011122000010020202";
        vector<string> ans;
        for (auto& w : words) {
            char r = row[tolower(w[0]) - 'a'];
            bool ok = true;
            for (char c : w)
                if (row[tolower(c) - 'a'] != r) {
                    ok = false;
                    break;
                }
            if (ok) ans.push_back(w);
        }
        return ans;
    }
};
