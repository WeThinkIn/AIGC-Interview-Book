class Solution {
public:
    vector<string> generateAbbreviations(string word) {
        vector<string> out;
        string path;
        auto dfs = [&](auto&& self, int i, int count) -> void {
            int len = path.size();
            if (i < word.size()) self(self, i + 1, count + 1);
            if (count) path += to_string(count);
            if (i == word.size())
                out.push_back(path);
            else {
                path += word[i];
                self(self, i + 1, 0);
            }
            path.resize(len);
        };
        dfs(dfs, 0, 0);
        return out;
    }
};
