class Solution {
    public int maxProfit(int k, int[] prices) {
        int n = prices.length;
        if (k >= n / 2) {
            int ans = 0;
            for (int i = 1; i < n; i++) ans += Math.max(0, prices[i] - prices[i - 1]);
            return ans;
        }
        int[] buy = new int[k + 1], sell = new int[k + 1];
        Arrays.fill(buy, Integer.MIN_VALUE);
        for (int x : prices)
            for (int j = 1; j <= k; j++) {
                buy[j] = Math.max(buy[j], sell[j - 1] - x);
                sell[j] = Math.max(sell[j], buy[j] + x);
            }
        return sell[k];
    }
}
