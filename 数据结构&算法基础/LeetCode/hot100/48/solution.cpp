class Solution {
public:
    void rotate(vector<vector<int>>& matrix) {
        int n = matrix.size();
        for (int i = 0; i < n / 2; ++i)
            for (int j = i; j < n - 1 - i; ++j) {
                int r = n - 1 - i, c = n - 1 - j, x = matrix[i][j];
                matrix[i][j] = matrix[c][i];
                matrix[c][i] = matrix[r][c];
                matrix[r][c] = matrix[j][r];
                matrix[j][r] = x;
            }
    }
};
