class Solution {
public:
    vector<vector<string>> findLadders(string beginWord, string endWord,
                                       vector<string>& wordList) {
        unordered_set<string> unused(wordList.begin(), wordList.end());
        if (!unused.count(endWord)) return {};
        unordered_map<string, vector<string>> prev;
        unordered_set<string> level{beginWord};
        unused.erase(beginWord);
        while (!level.empty() && !level.count(endWord)) {
            unordered_set<string> next;
            for (auto& s : level) {
                string t = s;
                for (int i = 0; i < t.size(); i++) {
                    for (char c = 'a'; c <= 'z'; c++) {
                        t[i] = c;
                        if (unused.count(t)) {
                            prev[t].push_back(s);
                            next.insert(t);
                        }
                    }
                    t[i] = s[i];
                }
            }
            for (auto& w : next) unused.erase(w);
            level.swap(next);
        }
        vector<vector<string>> out;
        vector<string> path{endWord};
        auto collect = [&](auto&& self, const string& s) -> void {
            if (s == beginWord) {
                out.emplace_back(path.rbegin(), path.rend());
                return;
            }
            auto it = prev.find(s);
            if (it == prev.end()) return;
            for (auto& w : it->second) {
                path.push_back(w);
                self(self, w);
                path.pop_back();
            }
        };
        collect(collect, endWord);
        return out;
    }
};
