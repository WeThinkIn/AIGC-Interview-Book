class Solution {
public:
    string shortestPalindrome(string s) {
        int n = s.size();
        vector<int> pi(n);
        for (int i = 1, j = 0; i < n; i++) {
            while (j && s[i] != s[j])
                j = pi[j - 1];
            if (s[i] == s[j]) ++j;
            pi[i] = j;
        }
        int j = 0;
        for (int i = n - 1; i >= 0; i--) {
            while (j && s[i] != s[j])
                j = pi[j - 1];
            if (s[i] == s[j]) j++;
        }
        return string(s.rbegin(), s.rbegin() + n - j) + s;
    }
};
