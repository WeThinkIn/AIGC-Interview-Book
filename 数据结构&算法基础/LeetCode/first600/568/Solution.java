class Solution {
    public int maxVacationDays(int[][] flights, int[][] days) {
        int n = days.length;
        int[] dp = new int[n];
        Arrays.fill(dp, -1);
        dp[0] = 0;
        for (int w = 0; w < days[0].length; w++) {
            int[] next = new int[n];
            Arrays.fill(next, -1);
            for (int i = 0; i < n; i++)
                if (dp[i] >= 0)
                    for (int j = 0; j < n; j++)
                        if (i == j || flights[i][j] != 0)
                            next[j] = Math.max(next[j], dp[i] + days[j][w]);
            dp = next;
        }
        int best = 0;
        for (int x : dp)
            best = Math.max(best, x);
        return best;
    }
}
