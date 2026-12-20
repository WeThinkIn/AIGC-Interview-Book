class Solution {
    public int[] findDiagonalOrder(int[][] mat) {
        int m = mat.length, n = mat[0].length, pos = 0;
        int[] out = new int[m * n];
        for (int d = 0; d < m + n - 1; d++) {
            int a = Math.max(0, d - n + 1), b = Math.min(d, m - 1);
            if (d % 2 == 0) {
                for (int i = b; i >= a; i--)
                    out[pos++] = mat[i][d - i];
            } else {
                for (int i = a; i <= b; i++)
                    out[pos++] = mat[i][d - i];
            }
        }
        return out;
    }
}
