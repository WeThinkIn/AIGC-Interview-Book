class Solution {
public:
    vector<int> findDuplicates(vector<int>& nums) {
        vector<int> ans;
        for (int v : nums) {
            int x = abs(v);
            if (nums[x - 1] < 0)
                ans.push_back(x);
            else
                nums[x - 1] *= -1;
        }
        for (int& x : nums)
            x = abs(x);
        return ans;
    }
};
