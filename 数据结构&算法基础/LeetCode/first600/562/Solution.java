class Solution {
    public int longestLine(int[][] mat) {
        int n = mat[0].length, ans = 0;
        int[] up = new int[n], diag = new int[n], anti = new int[n + 1];
        for (int[] row : mat) {
            int left = 0, prev = 0;
            for (int j = 0; j < n; j++) {
                int old = diag[j];
                if (row[j] == 0)
                    left = up[j] = diag[j] = anti[j] = 0;
                else {
                    left++;
                    up[j]++;
                    diag[j] = prev + 1;
                    anti[j] = anti[j + 1] + 1;
                    ans =
                        Math.max(ans, Math.max(Math.max(left, up[j]), Math.max(diag[j], anti[j])));
                }
                prev = old;
            }
        }
        return ans;
    }
}
