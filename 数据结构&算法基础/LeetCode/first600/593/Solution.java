class Solution {
    public boolean validSquare(int[] p1, int[] p2, int[] p3, int[] p4) {
        int[][] p = {p1, p2, p3, p4};
        int[] d = new int[6];
        int k = 0;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < i; j++) {
                int x = p[i][0] - p[j][0], y = p[i][1] - p[j][1];
                d[k++] = x * x + y * y;
            }
        Arrays.sort(d);
        return d[0] > 0 && d[0] == d[1] && d[1] == d[2] && d[2] == d[3] && d[4] == d[5]
            && d[4] == 2 * d[0];
    }
}
