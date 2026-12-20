class Solution {
public:
    vector<double> calcEquation(vector<vector<string>>& equations, vector<double>& values,
                                vector<vector<string>>& queries) {
        unordered_map<string, int> ids;
        for (auto& e : equations)
            for (auto& x : e)
                ids.emplace(x, ids.size());
        int n = ids.size();
        vector<int> parent(n), size(n, 1);
        iota(parent.begin(), parent.end(), 0);
        vector<double> weight(n, 1);
        auto find = [&](auto&& self, int x) -> int {
            int p = parent[x];
            if (x != p) {
                parent[x] = self(self, p);
                weight[x] *= weight[p];
            }
            return parent[x];
        };
        for (int i = 0; i < equations.size(); i++) {
            int x = ids[equations[i][0]], y = ids[equations[i][1]];
            int a = find(find, x), b = find(find, y);
            if (a == b) continue;
            double r = values[i] * weight[y] / weight[x];
            if (size[a] > size[b]) {
                swap(a, b);
                r = 1 / r;
            }
            parent[a] = b;
            weight[a] = r;
            size[b] += size[a];
        }
        vector<double> out;
        for (auto& q : queries) {
            auto x = ids.find(q[0]), y = ids.find(q[1]);
            if (x == ids.end() || y == ids.end() || find(find, x->second) != find(find, y->second))
                out.push_back(-1);
            else
                out.push_back(weight[x->second] / weight[y->second]);
        }
        return out;
    }
};
