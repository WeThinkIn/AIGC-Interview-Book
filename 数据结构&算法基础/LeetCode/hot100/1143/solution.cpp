class Solution {
public:
    int longestCommonSubsequence(string text1, string text2) {
        if (text1.size() < text2.size()) swap(text1, text2);
        vector<int> row(text2.size() + 1);
        for (char c : text1) {
            int diagonal = 0;
            for (int j = 1; j <= text2.size(); j++) {
                int above = row[j];
                if (c == text2[j - 1])
                    row[j] = diagonal + 1;
                else if (row[j - 1] > above)
                    row[j] = row[j - 1];
                diagonal = above;
            }
        }
        return row.back();
    }
};
