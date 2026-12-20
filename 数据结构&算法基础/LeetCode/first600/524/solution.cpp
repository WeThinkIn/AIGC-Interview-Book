class Solution {
public:
    string findLongestWord(string s, vector<string>& dictionary) {
        int n = s.size();
        vector<array<int, 26>> next(n + 1);
        next[n].fill(n);
        for (int i = n - 1; i >= 0; i--) {
            next[i] = next[i + 1];
            next[i][s[i] - 'a'] = i;
        }
        string best;
        for (auto& w : dictionary) {
            if (w.size() < best.size() || (w.size() == best.size() && w >= best)) continue;
            int i = 0;
            for (char c : w) {
                i = next[i][c - 'a'] + 1;
                if (i > n) break;
            }
            if (i <= n) best = w;
        }
        return best;
    }
};
