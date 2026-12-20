class Solution {
public:
    int minPathSum(vector<vector<int>>& grid) {
        vector<int> cost = grid[0];
        partial_sum(cost.begin(), cost.end(), cost.begin());
        for (size_t i = 1; i < grid.size(); ++i) {
            const auto& row = grid[i];
            cost[0] += row[0];
            for (size_t j = 1; j < row.size(); j++)
                cost[j] = min(cost[j - 1], cost[j]) + row[j];
        }
        return cost.back();
    }
};
