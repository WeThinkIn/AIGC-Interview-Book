class Solution {
public:
    vector<vector<int>> threeSum(vector<int>& nums) {
        sort(nums.begin(), nums.end());
        int n = nums.size();
        vector<vector<int>> ans;
        for (int i = 0; i + 2 < n; i++) {
            if (i && nums[i] == nums[i - 1]) continue;
            if (nums[i] + nums[i + 1] + nums[i + 2] > 0) break;
            if (nums[i] + nums[n - 1] + nums[n - 2] < 0) continue;
            int l = i + 1, r = n - 1;
            while (l < r) {
                int sum = nums[i] + nums[l] + nums[r];
                if (sum < 0)
                    ++l;
                else if (sum > 0)
                    --r;
                else {
                    int a = nums[l], b = nums[r];
                    ans.push_back({nums[i], a, b});
                    while (l < r && nums[l] == a) l++;
                    while (l < r && nums[r] == b) r--;
                }
            }
        }
        return ans;
    }
};
