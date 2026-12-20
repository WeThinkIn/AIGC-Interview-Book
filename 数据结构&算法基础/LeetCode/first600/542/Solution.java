class Solution {
    public int[][] updateMatrix(int[][] mat) {
        int m = mat.length, n = mat[0].length, inf = m + n;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (mat[i][j] != 0)
                    mat[i][j] =
                        1 + Math.min(i > 0 ? mat[i - 1][j] : inf, j > 0 ? mat[i][j - 1] : inf);
        for (int i = m - 1; i >= 0; i--)
            for (int j = n - 1; j >= 0; j--)
                mat[i][j] = Math.min(mat[i][j],
                    1 + Math.min(i + 1 < m ? mat[i + 1][j] : inf, j + 1 < n ? mat[i][j + 1] : inf));
        return mat;
    }
}
