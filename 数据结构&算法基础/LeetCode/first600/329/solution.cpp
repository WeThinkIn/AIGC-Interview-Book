class Solution {
public:
    int longestIncreasingPath(vector<vector<int>>& matrix) {
        int m = matrix.size(), n = matrix[0].size();
        vector<int> degree(m * n), q(m * n);
        int d[] = {-1, 0, 1, 0, -1};
        int head = 0, tail = 0, depth = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                int id = i * n + j;
                for (int k = 0; k < 4; k++) {
                    int r = i + d[k], c = j + d[k + 1];
                    if (r >= 0 && r < m && c >= 0 && c < n && matrix[r][c] > matrix[i][j])
                        degree[id]++;
                }
                if (degree[id] == 0) q[tail++] = id;
            }
        while (head < tail) {
            int stop = tail;
            depth++;
            while (head < stop) {
                int id = q[head++], i = id / n, j = id % n;
                for (int k = 0; k < 4; k++) {
                    int r = i + d[k], c = j + d[k + 1];
                    if (r >= 0 && r < m && c >= 0 && c < n && matrix[r][c] < matrix[i][j] &&
                        --degree[r * n + c] == 0)
                        q[tail++] = r * n + c;
                }
            }
        }
        return depth;
    }
};
