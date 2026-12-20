class Solution {
public:
    int leastBricks(vector<vector<int>>& wall) {
        unordered_map<int, int> cnt;
        int best = 0;
        for (auto& row : wall) {
            int p = 0;
            for (int i = 0; i + 1 < row.size(); i++) {
                p += row[i];
                best = max(best, ++cnt[p]);
            }
        }
        return wall.size() - best;
    }
};
