class Solution {
public:
    int shortestDistance(vector<vector<int>>& grid) {
        int m = grid.size(), n = grid[0].size(), stamp = 0, best = -1;
        vector<int> q(m * n), sum(m * n);
        int d[] = {0, 1, 0, -1, 0};
        for (int r = 0; r < m; r++)
            for (int c = 0; c < n; c++)
                if (grid[r][c] == 1) {
                    int head = 0, tail = 0, steps = 0;
                    q[tail++] = r * n + c;
                    best = -1;
                    while (head < tail) {
                        int end = tail;
                        steps++;
                        while (head < end) {
                            int p = q[head++];
                            for (int k = 0; k < 4; k++) {
                                int i = p / n + d[k], j = p % n + d[k + 1];
                                if (i < 0 || i >= m || j < 0 || j >= n || grid[i][j] != stamp)
                                    continue;
                                grid[i][j]--;
                                int v = i * n + j;
                                q[tail++] = v;
                                sum[v] += steps;
                                if (best < 0 || sum[v] < best) best = sum[v];
                            }
                        }
                    }
                    if (best == -1) return -1;
                    stamp--;
                }
        return best;
    }
};
