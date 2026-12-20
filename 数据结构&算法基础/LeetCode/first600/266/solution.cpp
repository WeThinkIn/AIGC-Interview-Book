class Solution {
public:
    bool canPermutePalindrome(string s) {
        bitset<256> odd;
        for (unsigned char c : s)
            odd.flip(c);
        return odd.count() <= 1;
    }
};
