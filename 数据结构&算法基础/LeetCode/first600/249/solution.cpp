class Solution {
public:
    vector<vector<string>> groupStrings(vector<string>& strings) {
        unordered_map<string, vector<string>> groups;
        for (auto& word : strings) {
            string k = word;
            for (auto& c : k)
                c = 'a' + (c - word[0] + 26) % 26;
            groups[k].push_back(word);
        }
        vector<vector<string>> ans;
        for (auto& [_, g] : groups)
            ans.push_back(move(g));
        return ans;
    }
};
