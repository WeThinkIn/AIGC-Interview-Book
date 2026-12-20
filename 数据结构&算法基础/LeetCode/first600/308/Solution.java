class NumMatrix {
    private final int[][] a, bit;
    private int prefix(int r, int c) {
        int ans = 0;
        for (int i = r; i > 0; i -= i & -i)
            for (int j = c; j > 0; j -= j & -j)
                ans += bit[i][j];
        return ans;
    }
    public NumMatrix(int[][] matrix) {
        int m = matrix.length, n = matrix[0].length;
        a = new int[m][n];
        bit = new int[m + 1][n + 1];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                update(i, j, matrix[i][j]);
    }
    public void update(int r, int c, int val) {
        int delta = val - a[r][c];
        a[r][c] = val;
        for (int i = r + 1; i < bit.length; i += i & -i)
            for (int j = c + 1; j < bit[i].length; j += j & -j)
                bit[i][j] += delta;
    }
    public int sumRegion(int i, int j, int r, int c) {
        return prefix(r + 1, c + 1) - prefix(r + 1, j) - prefix(i, c + 1) + prefix(i, j);
    }
}
