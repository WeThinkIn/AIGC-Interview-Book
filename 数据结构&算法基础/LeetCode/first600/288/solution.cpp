class ValidWordAbbr {
    unordered_map<string, string> seen;
    string abbr(const string& s) {
        if (s.size() <= 2) return s;
        return s.front() + to_string(s.size() - 2) + s.back();
    }

public:
    ValidWordAbbr(vector<string>& dictionary) {
        for (auto& w : dictionary) {
            auto [it, ok] = seen.emplace(abbr(w), w);
            if (!ok && it->second != w) it->second.clear();
        }
    }
    bool isUnique(string word) {
        auto it = seen.find(abbr(word));
        return it == seen.end() || it->second == word;
    }
};
