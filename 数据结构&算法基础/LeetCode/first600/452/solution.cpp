class Solution {
public:
    int findMinArrowShots(vector<vector<int>>& points) {
        sort(points.begin(), points.end(),
             [](const auto& a, const auto& b) { return a[1] < b[1]; });
        int arrows = 0, end = 0;
        for (auto& p : points)
            if (arrows == 0 || p[0] > end) {
                arrows++;
                end = p[1];
            }
        return arrows;
    }
};
