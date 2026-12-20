class Solution {
public:
    int maxProfit(vector<int>& prices) {
        int n = prices.size(), high = prices[n - 1], best = 0;
        for (int i = n - 2; i >= 0; --i) {
            if (prices[i] > high)
                high = prices[i];
            else
                best = max(best, high - prices[i]);
        }
        return best;
    }
};
