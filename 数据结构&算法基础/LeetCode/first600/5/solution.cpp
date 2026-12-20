class Solution {
public:
    string longestPalindrome(string s) {
        int m = 2 * s.size() + 1, center = 0, right = 0, best = 0, at = 0;
        vector<int> radius(m);
        for (int i = 0; i < m; i++) {
            int r = i < right ? min(right - i, radius[2 * center - i]) : 0;
            while (i - r > 0 && i + r + 1 < m &&
                   ((i - r - 1) % 2 == 0 || s[(i - r - 1) / 2] == s[(i + r + 1) / 2]))
                r++;
            radius[i] = r;
            if (i + r > right) {
                center = i;
                right = i + r;
            }
            if (r > best) {
                best = r;
                at = (i - r) / 2;
            }
        }
        return s.substr(at, best);
    }
};
