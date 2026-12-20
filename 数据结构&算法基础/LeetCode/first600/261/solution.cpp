class Solution {
public:
    bool validTree(int n, vector<vector<int>>& edges) {
        if (edges.size() != n - 1) return false;
        vector<int> p(n, -1);
        int count = n;
        for (auto& e : edges) {
            int a = e[0], b = e[1];
            while (p[a] >= 0)
                a = p[a];
            while (p[b] >= 0)
                b = p[b];
            if (a == b) continue;
            if (p[a] > p[b]) {
                int t = a;
                a = b;
                b = t;
            }
            p[a] += p[b];
            p[b] = a;
            count--;
        }
        return count == 1;
    }
};
