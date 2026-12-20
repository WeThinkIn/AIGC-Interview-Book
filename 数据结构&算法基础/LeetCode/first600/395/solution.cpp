class Solution {
public:
    int longestSubstring(string s, int k) {
        int n = s.size(), ans = 0;
        for (int target = 1; target <= 26 && target * k <= n; target++) {
            int cnt[26] = {};
            int l = 0, distinct = 0, ok = 0;
            for (int r = 0; r < n; r++) {
                int c = s[r] - 'a';
                if (cnt[c]++ == 0) distinct++;
                if (cnt[c] == k) ok++;
                while (distinct > target) {
                    int d = s[l++] - 'a';
                    if (cnt[d]-- == k) ok--;
                    if (cnt[d] == 0) distinct--;
                }
                if (ok == target) ans = max(ans, r - l + 1);
            }
            if (ans == n) break;
        }
        return ans;
    }
};
