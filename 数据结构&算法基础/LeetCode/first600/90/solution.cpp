class Solution {
public:
    vector<vector<int>> subsetsWithDup(vector<int>& nums) {
        sort(nums.begin(), nums.end());
        vector<vector<int>> out(1);
        int start = 0;
        for (int i = 0; i < nums.size(); i++) {
            int n = out.size();
            for (int j = i && nums[i] == nums[i - 1] ? start : 0; j < n; j++) {
                auto row = out[j];
                row.push_back(nums[i]);
                out.push_back(move(row));
            }
            start = n;
        }
        return out;
    }
};
