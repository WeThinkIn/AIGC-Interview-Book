class Solution {
public:
    int longestPalindrome(string s) {
        int count[128] = {}, pairs = 0;
        for (char c : s)
            if (++count[c] % 2 == 0) pairs += 2;
        return pairs + (pairs < s.size());
    }
};
