class Solution {
public:
    vector<int> countSmaller(vector<int>& nums) {
        vector<int> bit(20002), out(nums.size());
        for (int i = (int)nums.size() - 1; i >= 0; i--) {
            int k = nums[i] + 10001;
            for (int j = k - 1; j; j -= j & -j)
                out[i] += bit[j];
            for (int j = k; j < bit.size(); j += j & -j)
                bit[j]++;
        }
        return out;
    }
};
