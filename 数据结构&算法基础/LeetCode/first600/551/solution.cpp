class Solution {
public:
    bool checkRecord(string s) {
        int absent = 0, late = 0;
        for (char c : s) {
            if (c == 'A' && ++absent >= 2) return false;
            late = c == 'L' ? late + 1 : 0;
            if (late >= 3) return false;
        }
        return true;
    }
};
