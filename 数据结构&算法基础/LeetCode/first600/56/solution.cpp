class Solution {
public:
    vector<vector<int>> merge(vector<vector<int>>& intervals) {
        sort(intervals.begin(), intervals.end());
        vector<vector<int>> out;
        for (auto& row : intervals) {
            if (out.empty() || out.back()[1] < row[0])
                out.push_back(row);
            else
                out.back()[1] = max(out.back()[1], row[1]);
        }
        return out;
    }
};
