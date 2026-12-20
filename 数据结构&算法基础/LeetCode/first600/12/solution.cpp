class Solution {
public:
    string intToRoman(int num) {
        static const int values[] = {1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1};
        static const char* symbols[] = {"M",  "CM", "D",  "CD", "C",  "XC", "L",
                                        "XL", "X",  "IX", "V",  "IV", "I"};
        string s;
        for (int i = 0; num; i++)
            while (num >= values[i]) {
                num -= values[i];
                s += symbols[i];
            }
        return s;
    }
};
