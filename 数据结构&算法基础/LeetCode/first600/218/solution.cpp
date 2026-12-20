class Solution {
public:
    vector<vector<int>> getSkyline(vector<vector<int>>& buildings) {
        priority_queue<pair<int, int>> active;
        vector<vector<int>> ans;
        int i = 0, n = buildings.size();
        while (i < n || !active.empty()) {
            int x = i < n ? buildings[i][0] : INT_MAX;
            if (!active.empty()) x = min(x, active.top().second);
            while (i < n && buildings[i][0] == x) {
                active.emplace(buildings[i][2], buildings[i][1]);
                i++;
            }
            while (!active.empty() && active.top().second <= x)
                active.pop();
            int h = active.empty() ? 0 : active.top().first;
            if (ans.empty() || h != ans.back()[1]) ans.push_back({x, h});
        }
        return ans;
    }
};
