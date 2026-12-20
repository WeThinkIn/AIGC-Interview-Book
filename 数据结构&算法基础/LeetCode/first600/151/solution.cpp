class Solution {
public:
    string reverseWords(string s) {
        int w = 0, n = s.size();
        for (int i = 0; i < n;) {
            if (s[i] == ' ') {
                i++;
                continue;
            }
            if (w) s[w++] = ' ';
            int start = w;
            while (i < n && s[i] != ' ') s[w++] = s[i++];
            reverse(s.begin() + start, s.begin() + w);
        }
        s.resize(w);
        reverse(s.begin(), s.end());
        return s;
    }
};
