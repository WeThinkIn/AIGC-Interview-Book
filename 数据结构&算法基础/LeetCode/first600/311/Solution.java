class Solution {
    public int[][] multiply(int[][] mat1, int[][] mat2) {
        int m = mat1.length, k = mat2.length, n = mat2[0].length;
        int[][] cols = new int[k][], out = new int[m][n];
        for (int i = 0; i < k; i++) {
            int cnt = 0;
            for (int v : mat2[i])
                if (v != 0) cnt++;
            cols[i] = new int[cnt];
            for (int j = 0; j < n; j++)
                if (mat2[i][j] != 0) cols[i][--cnt] = j;
        }
        for (int i = 0; i < m; i++)
            for (int x = 0; x < k; x++)
                if (mat1[i][x] != 0)
                    for (int j : cols[x])
                        out[i][j] += mat1[i][x] * mat2[x][j];
        return out;
    }
}
