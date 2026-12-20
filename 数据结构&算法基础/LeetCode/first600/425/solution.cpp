class Solution {
public:
    vector<vector<string>> wordSquares(vector<string>& words) {
        int n = words[0].size();
        unordered_map<string, vector<int>> by;
        for (int i = 0; i < words.size(); i++)
            for (int len = 0; len < n; len++)
                by[words[i].substr(0, len)].push_back(i);
        vector<vector<string>> out;
        vector<string> path;
        auto dfs = [&](auto&& self) -> void {
            int k = path.size();
            if (k == n) {
                out.push_back(path);
                return;
            }
            string prefix;
            for (auto& s : path)
                prefix += s[k];
            auto p = by.find(prefix);
            if (p == by.end()) return;
            for (int i : p->second) {
                path.push_back(words[i]);
                self(self);
                path.pop_back();
            }
        };
        dfs(dfs);
        return out;
    }
};
