class Solution {
public:
    int minDistance(int height, int width, vector<int>& tree, vector<int>& squirrel,
                    vector<vector<int>>& nuts) {
        int total = 0, saving = INT_MIN;
        for (auto& p : nuts) {
            int dist = abs(p[0] - tree[0]) + abs(p[1] - tree[1]);
            int first = abs(p[0] - squirrel[0]) + abs(p[1] - squirrel[1]);
            total += 2 * dist;
            saving = max(saving, dist - first);
        }
        return total - saving;
    }
};
