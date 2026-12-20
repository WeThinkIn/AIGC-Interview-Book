class Solution {
public:
    vector<vector<int>> subsets(vector<int>& nums) {
        unsigned count = 1u << nums.size();
        vector<vector<int>> sets(count);
        for (unsigned mask = 1; mask < count; ++mask) {
            auto& row = sets[mask];
            row.reserve(__builtin_popcount(mask));
            for (unsigned bits = mask; bits; bits &= bits - 1)
                row.push_back(nums[__builtin_ctz(bits)]);
        }
        return sets;
    }
};
