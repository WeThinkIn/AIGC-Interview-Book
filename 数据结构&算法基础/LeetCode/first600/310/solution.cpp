class Solution {
public:
    vector<int> findMinHeightTrees(int n, vector<vector<int>>& edges) {
        if (n <= 2) return n == 1 ? vector<int>{0} : vector<int>{0, 1};
        vector<int> deg(n), link(n), q(n);
        int head = 0, tail = 0;
        for (auto& e : edges) {
            int a = e[0], b = e[1];
            deg[a]++;
            deg[b]++;
            link[a] ^= b;
            link[b] ^= a;
        }
        for (int i = 0; i < n; i++)
            if (deg[i] == 1) q[tail++] = i;
        while (n > 2) {
            int end = tail;
            n -= end - head;
            while (head < end) {
                int u = q[head++], v = link[u];
                link[v] ^= u;
                if (--deg[v] == 1) q[tail++] = v;
            }
        }
        return vector<int>(q.begin() + head, q.begin() + tail);
    }
};
