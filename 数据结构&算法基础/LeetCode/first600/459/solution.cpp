class Solution {
public:
    bool repeatedSubstringPattern(string s) {
        int n = s.size();
        vector<int> pi(n);
        for (int i = 1, j = 0; i < n; i++) {
            while (j > 0 && s[i] != s[j])
                j = pi[j - 1];
            if (s[i] == s[j]) j++;
            pi[i] = j;
        }
        int period = n - pi[n - 1];
        return period < n && n % period == 0;
    }
};
