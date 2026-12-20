class Solution {
public:
    bool checkInclusion(string s1, string s2) {
        int need[26] = {}, n = s1.size(), left = n;
        for (char c : s1)
            need[c - 'a']++;
        for (int i = 0; i < s2.size(); i++) {
            if (need[s2[i] - 'a']-- > 0) left--;
            if (i >= n && ++need[s2[i - n] - 'a'] > 0) left++;
            if (!left) return true;
        }
        return false;
    }
};
