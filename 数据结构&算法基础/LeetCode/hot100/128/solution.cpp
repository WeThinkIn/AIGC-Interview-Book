class Solution {
public:
    int longestConsecutive(vector<int>& nums) {
        unordered_set<int> s(nums.begin(), nums.end());
        int best = 0;
        for (int x : s) {
            if (x != INT_MIN && s.count(x - 1)) continue;
            int y = x;
            while (y != INT_MAX && s.count(y + 1)) ++y;
            best = max(best, y - x + 1);
        }
        return best;
    }
};
