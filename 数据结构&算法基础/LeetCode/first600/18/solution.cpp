class Solution {
public:
    vector<vector<int>> fourSum(vector<int>& nums, int target) {
        sort(nums.begin(), nums.end());
        vector<vector<int>> out;
        int n = nums.size();
        for (int i = 0; i + 3 < n; i++) {
            if (i > 0 && nums[i] == nums[i - 1]) continue;
            for (int j = i + 1; j + 2 < n; j++) {
                if (j > i + 1 && nums[j] == nums[j - 1]) continue;
                long long need = (long long)target - nums[i] - nums[j];
                if ((long long)nums[j + 1] + nums[j + 2] > need) break;
                if ((long long)nums[n - 2] + nums[n - 1] < need) continue;
                int l = j + 1, r = n - 1;
                while (l < r) {
                    long long sum = (long long)nums[l] + nums[r];
                    if (sum < need)
                        l++;
                    else if (sum > need)
                        r--;
                    else {
                        int x = nums[l], y = nums[r];
                        out.push_back({nums[i], nums[j], x, y});
                        while (l < r && nums[l] == x) l++;
                        while (l < r && nums[r] == y) r--;
                    }
                }
            }
        }
        return out;
    }
};
