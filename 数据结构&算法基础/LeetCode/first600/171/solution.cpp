class Solution {
public:
    int titleToNumber(string columnTitle) {
        int value = 0;
        for (char c : columnTitle) value = 26 * value + (c - 'A' + 1);
        return value;
    }
};
