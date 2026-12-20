class Solution {
public:
    int findLHS(vector<int>& nums) {
        unordered_map<int, int> count;
        for (int x : nums)
            count[x]++;
        int best = 0;
        for (auto [x, c] : count) {
            auto p = count.find(x + 1);
            if (p != count.end()) best = max(best, c + p->second);
        }
        return best;
    }
};
