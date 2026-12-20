class Solution {
public:
    vector<int> getRow(int rowIndex) {
        vector<int> row(rowIndex + 1, 1);
        long long x = 1;
        for (int j = 1; j <= rowIndex / 2; j++) {
            x = x * (rowIndex - j + 1) / j;
            row[j] = row[rowIndex - j] = x;
        }
        return row;
    }
};
