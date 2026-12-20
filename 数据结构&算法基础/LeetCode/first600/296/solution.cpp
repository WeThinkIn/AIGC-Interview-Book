class Solution {
public:
    int minTotalDistance(vector<vector<int>>& grid) {
        int m = grid.size(), n = grid[0].size(), count = 0;
        vector<int> rows(m), cols(n);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (grid[i][j] == 1) {
                    rows[i]++;
                    cols[j]++;
                    count++;
                }
        int ans = 0, s = 0;
        for (int x : rows) {
            s += x;
            ans += min(s, count - s);
        }
        s = 0;
        for (int x : cols) {
            s += x;
            ans += min(s, count - s);
        }
        return ans;
    }
};
