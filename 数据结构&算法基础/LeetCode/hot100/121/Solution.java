class Solution {
    public int maxProfit(int[] prices) {
        int low = Integer.MAX_VALUE, best = 0;
        for (int price : prices) {
            low = Math.min(low, price);
            best = Math.max(best, price - low);
        }
        return best;
    }
}
