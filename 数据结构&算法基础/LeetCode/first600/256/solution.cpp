class Solution {
public:
    int minCost(vector<vector<int>>& costs) {
        int a = 0, b = 0, c = 0;
        for (auto& row : costs) {
            int x = row[0] + min(b, c), y = row[1] + min(a, c), z = row[2] + min(a, b);
            a = x;
            b = y;
            c = z;
        }
        return min(a, min(b, c));
    }
};
