class Solution {
public:
    int longestCommonSubsequence(string text1, string text2) {
        if (text1.size() < text2.size()) swap(text1, text2);
        using Word = unsigned long long;
        int size = (text2.size() + 63) / 64;
        vector<vector<Word>> match(26, vector<Word>(size));
        vector<Word> row(size);
        for (int i = 0; i < text2.size(); i++)
            match[text2[i] - 'a'][i >> 6] |= Word(1) << (i & 63);
        for (char c : text1) {
            const auto& indices = match[c - 'a'];
            Word carry = 1, borrow = 0;
            for (int j = 0; j < size; j++) {
                Word prev = row[j], x = prev | indices[j], y = (prev << 1) | carry;
                carry = prev >> 63;
                Word delta = x - y;
                row[j] = x & ~(delta - borrow);
                borrow = (x < y) || (delta < borrow);
            }
        }
        int answer = 0;
        for (Word x : row)
            answer += __builtin_popcountll(x);
        return answer;
    }
};
