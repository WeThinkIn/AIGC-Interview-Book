class Solution {
public:
    bool validWordAbbreviation(string word, string abbr) {
        int n = word.size(), m = abbr.size(), p = 0;
        for (int i = 0; i < m;) {
            char c = abbr[i];
            if (c >= '0' && c <= '9') {
                if (c == '0') return false;
                int count = 0;
                while (i < m && abbr[i] >= '0' && abbr[i] <= '9') {
                    count = count * 10 + abbr[i++] - '0';
                    if (count > n - p) return false;
                }
                p += count;
            } else {
                if (p == n || word[p++] != c) return false;
                i++;
            }
        }
        return p == n;
    }
};
