class NumMatrix {
    private final long[][] s;
    public NumMatrix(int[][] a) {
        s = new long[a.length + 1][a[0].length + 1];
        for (int i = 0; i < a.length; i++) {
            long row = 0;
            for (int j = 0; j < a[0].length; j++) {
                row += a[i][j];
                s[i + 1][j + 1] = s[i][j + 1] + row;
            }
        }
    }
    public int sumRegion(int i, int j, int r, int c) {
        return (int) (s[r + 1][c + 1] - s[i][c + 1] - s[r + 1][j] + s[i][j]);
    }
}
