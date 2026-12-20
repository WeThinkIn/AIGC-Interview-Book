class Solution {
public:
    int islandPerimeter(vector<vector<int>>& grid) {
        int ans = 0;
        for (int i = 0; i < grid.size(); i++)
            for (int j = 0; j < grid[0].size(); j++)
                if (grid[i][j] == 1) {
                    ans += 4;
                    if (i > 0) ans -= 2 * grid[i - 1][j];
                    if (j > 0) ans -= 2 * grid[i][j - 1];
                }
        return ans;
    }
};
