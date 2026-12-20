class Solution {
public:
    string minAbbreviation(string target, vector<string>& dictionary) {
        int n = target.size(), all = (1 << n) - 1, keep = all, best = n;
        vector<int> masks;
        for (auto& word : dictionary)
            if (word.size() == n) {
                int mask = 0;
                for (int i = 0; i < n; i++)
                    if (word[i] != target[i]) mask |= 1 << i;
                masks.push_back(mask);
            }
        if (masks.empty()) return to_string(n);
        vector<char> seen(1 << n);
        auto search = [&](auto&& self, int mask) -> void {
            if (seen[mask]) return;
            seen[mask] = 1;
            int gap = all ^ mask;
            int cost = __builtin_popcount(mask) + __builtin_popcount(gap & ~(gap << 1));
            if (cost >= best) return;
            for (int d : masks)
                if (!(d & mask)) {
                    for (int r = d; r; r &= r - 1)
                        self(self, mask | (r & -r));
                    return;
                }
            keep = mask;
            best = cost;
        };
        search(search, 0);
        string ans;
        int run = 0;
        for (int i = 0; i < n; i++) {
            if ((keep >> i) & 1) {
                if (run) ans += to_string(run);
                ans += target[i];
                run = 0;
            } else
                run++;
        }
        if (run) ans += to_string(run);
        return ans;
    }
};
