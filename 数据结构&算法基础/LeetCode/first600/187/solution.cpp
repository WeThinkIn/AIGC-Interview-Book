class Solution {
public:
    vector<string> findRepeatedDnaSequences(string s) {
        vector<string> out;
        if (s.size() < 11) return out;
        vector<unsigned char> seen(1 << 20);
        int key = 0;
        for (int i = 0; i < s.size(); i++) {
            key = ((key << 2) | ((s[i] >> 1) & 3)) & 0xfffff;
            if (i < 9) continue;
            if (seen[key] == 1) out.push_back(s.substr(i - 9, 10));
            if (seen[key] < 2) ++seen[key];
        }
        return out;
    }
};
