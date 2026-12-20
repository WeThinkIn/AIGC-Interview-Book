class Solution {
    public int maxProfit(int[] prices) {
        int hold = -prices[0], cash = 0, prev = 0;
        for (int i = 1; i < prices.length; i++) {
            int old = cash;
            cash = Math.max(cash, hold + prices[i]);
            hold = Math.max(hold, prev - prices[i]);
            prev = old;
        }
        return cash;
    }
}
