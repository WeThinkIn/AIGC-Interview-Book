class Solution {
    public int maxProfit(int[] prices) {
        int first = Integer.MIN_VALUE, second = Integer.MIN_VALUE, sell1 = 0, sell2 = 0;
        for (int x : prices) {
            first = Math.max(first, -x);
            sell1 = Math.max(sell1, first + x);
            second = Math.max(second, sell1 - x);
            sell2 = Math.max(sell2, second + x);
        }
        return sell2;
    }
}
