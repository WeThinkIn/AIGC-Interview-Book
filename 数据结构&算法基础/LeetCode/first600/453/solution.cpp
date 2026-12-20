class Solution {
public:
    int minMoves(vector<int>& nums) {
        int low = nums[0];
        long long s = 0;
        for (int x : nums) {
            low = min(low, x);
            s += x;
        }
        return (int)(s - (long long)low * (int)nums.size());
    }
};
