class Solution {
public:
    int lengthOfLongestSubstringKDistinct(string s, int k) {
        int counts[256] = {}, distinct = 0, ans = 0, l = 0;
        for (int i = 0; i < s.size(); i++) {
            if (counts[(unsigned char)s[i]]++ == 0) distinct++;
            while (distinct > k) {
                if (--counts[(unsigned char)s[l++]] == 0) distinct--;
            }
            ans = max(ans, i - l + 1);
        }
        return ans;
    }
};
