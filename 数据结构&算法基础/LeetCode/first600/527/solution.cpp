class Solution {
public:
    vector<string> wordsAbbreviation(vector<string>& words) {
        int n = words.size();
        vector<int> ids(n), keep(n, 1);
        iota(ids.begin(), ids.end(), 0);
        sort(ids.begin(), ids.end(), [&](int i, int j) {
            auto& a = words[i];
            auto& b = words[j];
            if (a.size() != b.size()) return a.size() < b.size();
            if (a.back() != b.back()) return a.back() < b.back();
            return a < b;
        });
        for (int k = 1; k < n; k++) {
            int i = ids[k - 1], j = ids[k];
            auto& a = words[i];
            auto& b = words[j];
            if (a.size() != b.size() || a.back() != b.back()) continue;
            int p = 0;
            while (p < a.size() && a[p] == b[p])
                p++;
            keep[i] = max(keep[i], p + 1);
            keep[j] = p + 1;
        }
        vector<string> out;
        for (int i = 0; i < n; i++) {
            auto& w = words[i];
            int d = (int)w.size() - keep[i] - 1;
            out.push_back(d > 1 ? w.substr(0, keep[i]) + to_string(d) + w.back() : w);
        }
        return out;
    }
};
