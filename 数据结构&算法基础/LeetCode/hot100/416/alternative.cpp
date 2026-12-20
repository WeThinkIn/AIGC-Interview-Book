class Solution {
public:
    bool canPartition(vector<int>& nums) {
        int sum = 0;
        for (int x : nums)
            sum += x;
        if (sum % 2) return false;
        int target = sum / 2, hi = 0;
        vector<char> possible(target + 1);
        possible[0] = 1;
        for (int x : nums) {
            if (x > target) return false;
            hi = min(target, hi + x);
            for (int i = hi; i >= x; --i)
                possible[i] |= possible[i - x];
            if (possible[target]) return true;
        }
        return false;
    }
};
