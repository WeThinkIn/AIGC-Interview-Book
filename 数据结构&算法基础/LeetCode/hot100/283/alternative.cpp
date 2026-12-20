class Solution {
public:
    void moveZeroes(vector<int>& nums) {
        int n = nums.size(), w = 0;
        while (w < n && nums[w] != 0)
            ++w;
        for (int r = w + 1; r < n; ++r) {
            if (nums[r] == 0) continue;
            nums[w++] = nums[r];
            nums[r] = 0;
        }
    }
};
