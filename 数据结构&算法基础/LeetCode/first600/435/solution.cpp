class Solution {
public:
    int eraseOverlapIntervals(vector<vector<int>>& intervals) {
        sort(intervals.begin(), intervals.end(),
             [](const auto& a, const auto& b) { return a[1] < b[1]; });
        int end = INT_MIN, ans = 0;
        for (auto& p : intervals)
            if (p[0] < end)
                ans++;
            else
                end = p[1];
        return ans;
    }
};
