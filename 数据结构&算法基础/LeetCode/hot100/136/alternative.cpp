class Solution {
public:
    int singleNumber(vector<int>& nums) {
        int n = nums.size(), a = 0, b = 0, c = 0, d = 0, i = 0;
        for (; i + 3 < n; i += 4) {
            a ^= nums[i];
            b ^= nums[i + 1];
            c ^= nums[i + 2];
            d ^= nums[i + 3];
        }
        int result = (a ^ b) ^ (c ^ d);
        while (i < n)
            result ^= nums[i++];
        return result;
    }
};
