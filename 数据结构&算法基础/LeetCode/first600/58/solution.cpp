class Solution {
public:
    int lengthOfLastWord(string s) {
        int i = s.size();
        while (i > 0 && s[i - 1] == ' ') i--;
        int end = i;
        while (i > 0 && s[i - 1] != ' ') i--;
        return end - i;
    }
};
