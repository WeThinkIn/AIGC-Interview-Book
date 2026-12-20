class Solution {
public:
    int numberOfBoomerangs(vector<vector<int>>& points) {
        int ans = 0;
        unordered_map<int, int> count;
        count.reserve(points.size());
        for (const auto& p : points) {
            count.clear();
            for (const auto& q : points) {
                int x = q[0] - p[0], y = q[1] - p[1];
                ans += 2 * count[x * x + y * y]++;
            }
        }
        return ans;
    }
};
