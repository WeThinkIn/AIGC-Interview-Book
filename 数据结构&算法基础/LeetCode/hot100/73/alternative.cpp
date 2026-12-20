class Solution {
public:
    void setZeroes(vector<vector<int>>& matrix) {
        int m = matrix.size(), n = matrix[0].size();
        vector<char> row(m), col(n);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (matrix[i][j] == 0) row[i] = col[j] = 1;
            }
        for (int i = 0; i < m; i++) {
            if (row[i])
                fill(matrix[i].begin(), matrix[i].end(), 0);
            else
                for (int j = 0; j < n; j++)
                    if (col[j]) matrix[i][j] = 0;
        }
    }
};
