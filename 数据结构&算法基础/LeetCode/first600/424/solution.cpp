class Solution {
public:
    int characterReplacement(string s, int k) {
        int f[26] = {}, best = 0, l = 0;
        for (int r = 0; r < s.size(); r++) {
            best = max(best, ++f[s[r] - 'A']);
            if (r - l + 1 > best + k) --f[s[l++] - 'A'];
        }
        return s.size() - l;
    }
};
