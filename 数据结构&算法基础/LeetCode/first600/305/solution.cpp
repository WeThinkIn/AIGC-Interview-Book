class Solution {
public:
    vector<int> numIslands2(int m, int n, vector<vector<int>>& positions) {
        vector<int> p(m * n, -1), size(m * n), ans;
        int count = 0, d[] = {0, 1, 0, -1, 0};
        for (auto& cell : positions) {
            int r = cell[0], c = cell[1], id = r * n + c;
            if (p[id] == -1) {
                p[id] = id;
                size[id] = 1;
                count++;
                for (int k = 0; k < 4; k++) {
                    int i = r + d[k], j = c + d[k + 1];
                    if (i < 0 || i >= m || j < 0 || j >= n || p[i * n + j] == -1) continue;
                    int a = id, b = i * n + j;
                    while (p[a] != a) {
                        p[a] = p[p[a]];
                        a = p[a];
                    }
                    while (p[b] != b) {
                        p[b] = p[p[b]];
                        b = p[b];
                    }
                    if (a == b) continue;
                    if (size[a] < size[b]) {
                        int t = a;
                        a = b;
                        b = t;
                    }
                    p[b] = a;
                    size[a] += size[b];
                    count--;
                }
            }
            ans.push_back(count);
        }
        return ans;
    }
};
