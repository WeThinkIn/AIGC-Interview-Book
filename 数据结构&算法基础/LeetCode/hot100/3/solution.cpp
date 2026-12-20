class Solution {
public:
    int lengthOfLongestSubstring(string s) {
        int last[256] = {}, start = 0, best = 0;
        for (int i = 0; i < s.size(); i++) {
            unsigned char c = s[i];
            start = max(start, last[c]);
            best = max(best, i - start + 1);
            last[c] = i + 1;
        }
        return best;
    }
};
