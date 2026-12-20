class Solution {
public:
    int findSubstringInWraproundString(string s) {
        int best[26] = {}, prev = -2, len = 0, ans = 0;
        for (char c : s) {
            int x = c - 'a';
            len = (prev + 1) % 26 == x ? len + 1 : 1;
            if (len > best[x]) {
                ans += len - best[x];
                best[x] = len;
            }
            prev = x;
        }
        return ans;
    }
};
