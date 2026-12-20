class Solution {
public:
    int wordsTyping(vector<string>& sentence, int rows, int cols) {
        string s;
        for (auto& word : sentence) {
            s += word;
            s += ' ';
        }
        int len = s.size();
        vector<int> offset(len);
        for (int i = 0; i < len; i++)
            if (s[i] == ' ')
                offset[i] = 1;
            else if (i > 0)
                offset[i] = offset[i - 1] - 1;
        long long p = 0;
        while (rows-- > 0) {
            p += cols;
            p += offset[p % len];
        }
        return p / len;
    }
};
