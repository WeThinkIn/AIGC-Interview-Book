class Solution {
public:
    string frequencySort(string s) {
        int f[128] = {};
        string chars;
        for (char c : s)
            if (++f[c] == 1) chars += c;
        sort(chars.begin(), chars.end(), [&](char a, char b) { return f[a] > f[b]; });
        string ans;
        ans.reserve(s.size());
        for (char c : chars)
            ans.append(f[c], c);
        return ans;
    }
};
