class Solution {
public:
    string removeKdigits(string num, int k) {
        int len = 0;
        for (char c : num) {
            while (k && len && num[len - 1] > c) {
                --k;
                --len;
            }
            num[len++] = c;
        }
        len -= k;
        int start = 0;
        while (start < len && num[start] == '0')
            ++start;
        return start == len ? "0" : num.substr(start, len - start);
    }
};
