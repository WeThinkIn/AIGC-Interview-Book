class Solution {
public:
    int maxProfit(vector<int>& prices) {
        int first = INT_MIN, second = INT_MIN, sell1 = 0, sell2 = 0;
        for (int x : prices) {
            first = max(first, -x);
            sell1 = max(sell1, first + x);
            second = max(second, sell1 - x);
            sell2 = max(sell2, second + x);
        }
        return sell2;
    }
};
