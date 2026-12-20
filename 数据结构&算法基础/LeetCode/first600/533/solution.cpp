class Solution {
public:
    int findBlackPixel(vector<vector<char>>& picture, int target) {
        int n = picture[0].size(), ans = 0;
        vector<int> col(n);
        unordered_map<string, int> freq;
        for (auto& row : picture) {
            int count = 0;
            for (int j = 0; j < n; j++)
                if (row[j] == 'B') {
                    count++;
                    col[j]++;
                }
            if (count == target) freq[string(row.begin(), row.end())]++;
        }
        for (auto& [s, c] : freq)
            if (c == target)
                for (int j = 0; j < n; j++)
                    if (col[j] == target && s[j] == 'B') ans += target;
        return ans;
    }
};
