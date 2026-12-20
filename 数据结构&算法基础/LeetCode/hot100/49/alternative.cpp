class Solution {
public:
    vector<vector<string>> groupAnagrams(vector<string>& strs) {
        unordered_map<string, size_t> bucket;
        bucket.reserve(strs.size());
        vector<vector<string>> out;
        for (const auto& w : strs) {
            string key = w;
            sort(key.begin(), key.end());
            auto [it, added] = bucket.try_emplace(move(key), out.size());
            if (added) out.emplace_back();
            out[it->second].push_back(w);
        }
        return out;
    }
};
