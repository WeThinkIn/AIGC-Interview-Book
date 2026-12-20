class Solution {
public:
    int findLUSlength(string a, string b) {
        return a == b ? -1 : (int)max(a.size(), b.size());
    }
};
