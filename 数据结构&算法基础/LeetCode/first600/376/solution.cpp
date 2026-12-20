class Solution {
public:
    int wiggleMaxLength(vector<int>& nums) {
        int ans = 1, prev = 0;
        for (int i = 1; i < nums.size(); i++) {
            if (nums[i] > nums[i - 1] && prev <= 0) {
                ans++;
                prev = 1;
            } else if (nums[i] < nums[i - 1] && prev >= 0) {
                ans++;
                prev = -1;
            }
        }
        return ans;
    }
};
