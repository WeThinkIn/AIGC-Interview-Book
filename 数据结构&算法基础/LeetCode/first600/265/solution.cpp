class Solution {
public:
    int minCostII(vector<vector<int>>& costs) {
        int a = 0, b = 0, index = -1;
        for (auto& row : costs) {
            int x = INT_MAX, y = INT_MAX, p = -1;
            for (int j = 0; j < row.size(); j++) {
                int price = row[j] + (j == index ? b : a);
                if (price < x) {
                    y = x;
                    x = price;
                    p = j;
                } else if (price < y)
                    y = price;
            }
            a = x;
            b = y;
            index = p;
        }
        return a;
    }
};
