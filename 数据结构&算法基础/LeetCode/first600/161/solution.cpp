class Solution {
public:
    bool isOneEditDistance(string s, string t) {
        if (s.size() > t.size()) s.swap(t);
        int m = s.size(), n = t.size();
        if (n - m > 1) return false;
        int i = 0;
        while (i < m && s[i] == t[i])
            i++;
        if (i == m) return n > m;
        if (m == n) i++;
        for (; i < m; i++)
            if (s[i] != t[i + n - m]) return false;
        return true;
    }
};
