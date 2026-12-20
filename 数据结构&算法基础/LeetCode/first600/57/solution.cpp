class Solution {
public:
    vector<vector<int>> insert(vector<vector<int>>& intervals, vector<int>& newInterval) {
        vector<vector<int>> out;
        int i = 0, n = intervals.size(), a = newInterval[0], b = newInterval[1];
        while (i < n && intervals[i][1] < a) out.push_back(intervals[i++]);
        while (i < n && intervals[i][0] <= b) {
            a = min(a, intervals[i][0]);
            b = max(b, intervals[i][1]);
            i++;
        }
        out.push_back({a, b});
        out.insert(out.end(), intervals.begin() + i, intervals.end());
        return out;
    }
};
