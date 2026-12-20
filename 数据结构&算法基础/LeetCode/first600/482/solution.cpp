class Solution {
public:
    string licenseKeyFormatting(string s, int k) {
        string out;
        int run = 0;
        for (int i = (int)s.size() - 1; i >= 0; i--) {
            if (s[i] == '-') continue;
            if (run == k) {
                out += '-';
                run = 0;
            }
            out += toupper(s[i]);
            run++;
        }
        reverse(out.begin(), out.end());
        return out;
    }
};
