class Solution {
public:
    void rotate(vector<int>& nums, int k) {
        k %= nums.size();
        if (k) std::rotate(nums.begin(), nums.end() - k, nums.end());
    }
};
