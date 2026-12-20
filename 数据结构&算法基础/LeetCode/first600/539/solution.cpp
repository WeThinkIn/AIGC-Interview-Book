class Solution {
public:
    int findMinDifference(vector<string>& timePoints) {
        if (timePoints.size() > 1440) return 0;
        bool seen[1440] = {};
        for (auto& s : timePoints) {
            int t = ((s[0] - '0') * 10 + s[1] - '0') * 60 + (s[3] - '0') * 10 + s[4] - '0';
            if (seen[t]) return 0;
            seen[t] = true;
        }
        int first = -1, prev = -1, best = 1440;
        for (int t = 0; t < 1440; t++)
            if (seen[t]) {
                if (prev < 0)
                    first = t;
                else
                    best = min(best, t - prev);
                prev = t;
            }
        return min(best, first + 1440 - prev);
    }
};
