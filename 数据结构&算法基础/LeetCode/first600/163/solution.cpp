class Solution {
public:
    vector<vector<int>> findMissingRanges(vector<int>& nums, int lower, int upper) {
        vector<vector<int>> ans;
        long long start = lower;
        for (int x : nums) {
            if (start < x) ans.push_back({(int)start, x - 1});
            start = (long long)x + 1;
        }
        if (start <= upper) ans.push_back({(int)start, upper});
        return ans;
    }
};
