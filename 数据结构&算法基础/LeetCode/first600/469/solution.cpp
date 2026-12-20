class Solution {
public:
    bool isConvex(vector<vector<int>>& points) {
        int sign = 0, n = points.size();
        for (int i = 0; i < n; i++) {
            auto& a = points[i];
            auto& b = points[(i + 1) % n];
            auto& c = points[(i + 2) % n];
            long long cross =
                1LL * (b[0] - a[0]) * (c[1] - b[1]) - 1LL * (b[1] - a[1]) * (c[0] - b[0]);
            if (!cross) continue;
            int dir = cross > 0 ? 1 : -1;
            if (sign && sign != dir) return false;
            sign = dir;
        }
        return true;
    }
};
