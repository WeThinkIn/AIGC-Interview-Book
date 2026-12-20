class Solution {
public:
    int maxPoints(vector<vector<int>>& points) {
        int n = points.size(), best = 0;
        for (int i = 0; i < n && best < n - i; i++) {
            unordered_map<long long, int> cnt;
            int same = 0;
            for (int j = i + 1; j < n; j++) {
                int x = points[j][0] - points[i][0], y = points[j][1] - points[i][1];
                int d = gcd(x, y);
                x /= d;
                y /= d;
                if (x < 0 || (x == 0 && y < 0)) {
                    x = -x;
                    y = -y;
                }
                long long key = 1LL * x * 100000 + y;
                same = max(same, ++cnt[key]);
            }
            best = max(best, same + 1);
        }
        return best;
    }
};
