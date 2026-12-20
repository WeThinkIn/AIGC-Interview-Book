class Solution {
public:
    int trapRainWater(vector<vector<int>>& heightMap) {
        int m = heightMap.size(), n = heightMap[0].size(), ans = 0;
        using Cell = array<int, 3>;
        priority_queue<Cell, vector<Cell>, greater<Cell>> q;
        vector<vector<char>> seen(m, vector<char>(n));
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                if (!i || !j || i == m - 1 || j == n - 1) {
                    q.push({heightMap[i][j], i, j});
                    seen[i][j] = 1;
                }
        int d[] = {0, 1, 0, -1, 0};
        while (!q.empty()) {
            auto [h, r, c] = q.top();
            q.pop();
            for (int k = 0; k < 4; k++) {
                int i = r + d[k], j = c + d[k + 1];
                if (i < 0 || i >= m || j < 0 || j >= n || seen[i][j]) continue;
                seen[i][j] = 1;
                int x = heightMap[i][j];
                ans += max(0, h - x);
                q.push({max(x, h), i, j});
            }
        }
        return ans;
    }
};
