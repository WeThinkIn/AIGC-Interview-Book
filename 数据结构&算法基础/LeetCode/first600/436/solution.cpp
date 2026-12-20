class Solution {
public:
    vector<int> findRightInterval(vector<vector<int>>& intervals) {
        vector<pair<int, int>> starts;
        int n = intervals.size();
        for (int i = 0; i < n; i++)
            starts.emplace_back(intervals[i][0], i);
        sort(starts.begin(), starts.end());
        vector<int> out(n, -1);
        for (int i = 0; i < n; i++) {
            auto p = lower_bound(starts.begin(), starts.end(), make_pair(intervals[i][1], -1));
            if (p != starts.end()) out[i] = p->second;
        }
        return out;
    }
};
