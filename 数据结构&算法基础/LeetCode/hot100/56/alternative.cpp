class Solution {
public:
    vector<vector<int>> merge(vector<vector<int>>& intervals) {
        int high = 0;
        for (const auto& row : intervals)
            high = max(high, row[0]);
        vector<int> end(high + 1, -1);
        for (const auto& row : intervals)
            end[row[0]] = max(end[row[0]], row[1]);
        vector<vector<int>> result;
        for (int x = 0; x <= high; ++x) {
            if (end[x] < 0) continue;
            if (result.empty() || x > result.back()[1])
                result.push_back({x, end[x]});
            else
                result.back()[1] = max(result.back()[1], end[x]);
        }
        return result;
    }
};
