class Solution {
public:
    vector<vector<string>> groupAnagrams(vector<string>& strs) {
        unordered_map<string, vector<string>> groups;
        groups.reserve(strs.size());
        for (auto& w : strs) {
            string key(26, 0);
            for (char c : w) ++key[c - 'a'];
            groups[key].push_back(w);
        }
        vector<vector<string>> out;
        out.reserve(groups.size());
        for (auto& [k, g] : groups) out.push_back(move(g));
        return out;
    }
};
