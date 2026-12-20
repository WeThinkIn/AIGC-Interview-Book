class Solution {
public:
    vector<vector<int>> combinationSum(vector<int>& candidates, int target) {
        sort(candidates.begin(), candidates.end());
        vector<vector<vector<int>>> ways(target + 1);
        ways[0].emplace_back();
        for (int x : candidates) {
            for (int s = x; s <= target; s++) {
                for (const auto& row : ways[s - x]) {
                    auto& output = ways[s].emplace_back();
                    output.reserve(row.size() + 1);
                    output.insert(output.end(), row.begin(), row.end());
                    output.push_back(x);
                }
            }
        }
        return std::move(ways[target]);
    }
};
