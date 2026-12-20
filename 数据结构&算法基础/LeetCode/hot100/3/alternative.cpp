class Solution {
public:
    int lengthOfLongestSubstring(string s) {
        bool inside[256] = {};
        int l = 0, best = 0;
        for (int r = 0; r < s.size(); r++) {
            unsigned char c = s[r];
            while (inside[c])
                inside[(unsigned char)s[l++]] = false;
            inside[c] = true;
            best = max(best, r - l + 1);
        }
        return best;
    }
};
