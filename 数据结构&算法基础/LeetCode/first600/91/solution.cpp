class Solution {
public:
    int numDecodings(string s) {
        unsigned a = 1, b = 1;
        for (int i = 0; i < s.size(); i++) {
            unsigned ways = s[i] == '0' ? 0 : b;
            if (i > 0 && (s[i - 1] == '1' || (s[i - 1] == '2' && s[i] <= '6'))) ways += a;
            a = b;
            b = ways;
        }
        return b;
    }
};
