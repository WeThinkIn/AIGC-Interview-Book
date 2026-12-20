class Solution {
public:
    int maxProfit(vector<int>& prices) {
        int hold = -prices[0], cash = 0, prev = 0;
        for (int i = 1; i < prices.size(); i++) {
            int old = cash;
            cash = max(cash, hold + prices[i]);
            hold = max(hold, prev - prices[i]);
            prev = old;
        }
        return cash;
    }
};
