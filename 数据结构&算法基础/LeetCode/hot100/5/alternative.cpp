class Solution {
public:
    string longestPalindrome(string s) {
        int n = s.size(), start = 0, best = 0;
        for (int i = 0; i < n;) {
            int left = i++;
            while (i < n && s[left] == s[i])
                ++i;
            int right = i;
            while (left > 0 && right < n && s[left - 1] == s[right]) {
                --left;
                ++right;
            }
            if (right - left > best) {
                start = left;
                best = right - left;
            }
        }
        return s.substr(start, best);
    }
};
