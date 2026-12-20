class Solution {
public:
    int maxProfit(vector<int>& prices) {
        int low = INT_MAX, best = 0;
        for (int price : prices) {
            low = min(low, price);
            best = max(best, price - low);
        }
        return best;
    }
};
