class Solution {
public:
    vector<vector<int>> generate(int numRows) {
        vector<vector<int>> rows;
        rows.reserve(numRows);
        for (int i = 0; i < numRows; i++) {
            auto& row = rows.emplace_back(i + 1, 1);
            long long value = 1;
            for (int j = 1; j <= i / 2; j++) {
                value = value * (i - j + 1) / j;
                row[j] = row[i - j] = value;
            }
        }
        return rows;
    }
};
