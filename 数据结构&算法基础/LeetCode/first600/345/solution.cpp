class Solution {
public:
    string reverseVowels(string s) {
        auto vowel = [](char c) {
            switch (c | 32) {
                case 'a':
                case 'e':
                case 'i':
                case 'o':
                case 'u':
                    return true;
                default:
                    return false;
            }
        };
        int i = 0, j = (int)s.size() - 1;
        while (i < j) {
            if (!vowel(s[i]))
                i++;
            else if (!vowel(s[j]))
                j--;
            else
                swap(s[i++], s[j--]);
        }
        return s;
    }
};
