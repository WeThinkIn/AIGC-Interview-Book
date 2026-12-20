class Solution {
    private int dfs(int mask, int u, int len, int m, int n, int[][] memo) {
        if (len == n) return 1;
        if (memo[mask][u] > 0) return memo[mask][u] - 1;
        int total = len >= m ? 1 : 0;
        for (int v = 0; v < 9; v++) {
            if ((mask >> v & 1) != 0) continue;
            int r = u / 3 + v / 3, c = u % 3 + v % 3;
            if (r % 2 == 0 && c % 2 == 0 && (mask >> (r / 2 * 3 + c / 2) & 1) == 0) continue;
            total += dfs(mask | (1 << v), v, len + 1, m, n, memo);
        }
        memo[mask][u] = total + 1;
        return total;
    }
    public int numberOfPatterns(int m, int n) {
        int[][] memo = new int[512][9];
        int ans = 0;
        for (int i = 0; i < 9; i++)
            ans += dfs(1 << i, i, 1, m, n, memo);
        return ans;
    }
}
