class Solution {
    using Key = array<unsigned long long, 3>;
    struct Hash {
        size_t operator()(const Key& x) const {
            unsigned long long h = x[0];
            for (int i = 1; i < 3; ++i)
                h ^= x[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };

public:
    vector<vector<string>> groupAnagrams(vector<string>& strs) {
        unordered_map<Key, size_t, Hash> index;
        index.reserve(strs.size());
        vector<vector<string>> out;
        for (const auto& s : strs) {
            Key key{};
            for (char c : s) {
                int x = c - 'a';
                key[x / 9] += 1ULL << ((x % 9) * 7);
            }
            auto slot = index.try_emplace(key, out.size());
            if (slot.second) out.emplace_back();
            out[slot.first->second].push_back(s);
        }
        return out;
    }
};
