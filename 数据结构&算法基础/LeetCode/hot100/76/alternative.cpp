class Solution {
public:
    string minWindow(string s, string t) {
        int required[128] = {}, freq[128] = {}, want = 0, have = 0;
        for (unsigned char c : t)
            if (required[c]++ == 0) ++want;
        if (!want) return "";
        vector<int> indices;
        int best = s.size() + 1, pos = -1, head = 0;
        for (int r = 0; r < s.size(); ++r) {
            unsigned char c = s[r];
            if (!required[c]) continue;
            indices.push_back(r);
            if (++freq[c] == required[c]) ++have;
            while (have == want) {
                int l = indices[head++];
                if (r - l + 1 < best) {
                    best = r - l + 1;
                    pos = l;
                }
                unsigned char old = s[l];
                if (freq[old]-- == required[old]) --have;
            }
        }
        return pos < 0 ? "" : s.substr(pos, best);
    }
};
