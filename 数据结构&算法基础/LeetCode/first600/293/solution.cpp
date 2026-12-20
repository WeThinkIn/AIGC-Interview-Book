class Solution {
public:
    vector<string> generatePossibleNextMoves(string s) {
        vector<string> out;
        for (int i = 1; i < s.size(); i++)
            if (s[i] == '+' && s[i - 1] == '+') {
                s[i] = s[i - 1] = '-';
                out.push_back(s);
                s[i] = s[i - 1] = '+';
            }
        return out;
    }
};
