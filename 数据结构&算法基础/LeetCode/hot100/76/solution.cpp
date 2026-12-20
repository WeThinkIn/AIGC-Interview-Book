class Solution {
public:
    string minWindow(string s, string t) {
        int need[128] = {};
        for (char c : t) need[c]++;
        int missing = t.size(), l = 0, at = -1, best = INT_MAX;
        for (int r = 0; r < s.size(); r++) {
            if (need[s[r]]-- > 0) missing--;
            while (missing == 0) {
                if (r - l + 1 < best) {
                    best = r - l + 1;
                    at = l;
                }
                if (++need[s[l++]] > 0) missing++;
            }
        }
        return at < 0 ? "" : s.substr(at, best);
    }
};
