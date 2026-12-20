class Solution {
    public int minCost(int[][] costs) {
        int a = 0, b = 0, c = 0;
        for (int[] row : costs) {
            int x = row[0] + Math.min(b, c), y = row[1] + Math.min(a, c),
                z = row[2] + Math.min(a, b);
            a = x;
            b = y;
            c = z;
        }
        return Math.min(a, Math.min(b, c));
    }
}
