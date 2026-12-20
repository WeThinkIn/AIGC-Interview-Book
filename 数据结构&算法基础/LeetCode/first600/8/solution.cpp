class Solution {
public:
    int myAtoi(string s) {
        int n = s.size(), i = 0;
        while (i < n && s[i] == ' ') i++;
        bool neg = i < n && s[i] == '-';
        if (i < n && (s[i] == '-' || s[i] == '+')) i++;
        int v = 0, limit = neg ? INT_MIN : -INT_MAX;
        while (i < n && s[i] >= '0' && s[i] <= '9') {
            int digit = s[i] - '0';
            if (v < limit / 10 || v * 10 < limit + digit) return neg ? INT_MIN : INT_MAX;
            v = v * 10 - digit;
            i++;
        }
        return neg ? v : -v;
    }
};
