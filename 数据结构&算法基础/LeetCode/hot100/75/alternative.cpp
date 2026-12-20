class Solution {
public:
    void sortColors(vector<int>& nums) {
        int counts[3] = {};
        for (int x : nums)
            ++counts[x];
        auto it = nums.begin();
        for (int color = 0; color < 3; ++color)
            it = fill_n(it, counts[color], color);
    }
};
