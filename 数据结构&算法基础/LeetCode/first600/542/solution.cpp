class Solution {
public:
    vector<vector<int>> updateMatrix(vector<vector<int>>& mat) {
        int m = mat.size(), n = mat[0].size(), inf = m + n;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (mat[i][j] != 0)
                    mat[i][j] = 1 + min(i > 0 ? mat[i - 1][j] : inf, j > 0 ? mat[i][j - 1] : inf);
        for (int i = m - 1; i >= 0; i--)
            for (int j = n - 1; j >= 0; j--)
                mat[i][j] = min(mat[i][j], 1 + min(i + 1 < m ? mat[i + 1][j] : inf,
                                                   j + 1 < n ? mat[i][j + 1] : inf));
        return mat;
    }
};
