class Solution {
public:
    int minMoves2(vector<int>& nums) {
        auto mid = nums.begin() + nums.size() / 2;
        nth_element(nums.begin(), mid, nums.end());
        long long ans = 0;
        for (int x : nums)
            ans += abs((long long)x - *mid);
        return (int)ans;
    }
};
