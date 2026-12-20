class Solution {
    public int maxSumSubmatrix(int[][] matrix, int k) {
        int m = matrix.length, n = matrix[0].length, best = Integer.MIN_VALUE;
        boolean byRow = m <= n;
        int a = Math.min(m, n), b = Math.max(m, n);
        for (int l = 0; l < a; l++) {
            int[] sums = new int[b];
            for (int r = l; r < a; r++) {
                TreeSet<Integer> prev = new TreeSet<>();
                prev.add(0);
                int s = 0;
                for (int j = 0; j < b; j++) {
                    sums[j] += byRow ? matrix[r][j] : matrix[j][r];
                    s += sums[j];
                    Integer p = prev.ceiling(s - k);
                    if (p != null) best = Math.max(best, s - p);
                    if (best == k) return k;
                    prev.add(s);
                }
            }
        }
        return best;
    }
}
