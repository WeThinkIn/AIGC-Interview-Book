class Solution {
public:
    bool canPartition(vector<int>& nums) {
        int total = accumulate(nums.begin(), nums.end(), 0);
        if (total % 2) return false;
        int goal = total / 2;
        bitset<10001> reachable;
        reachable.set(0);
        for (int x : nums) {
            reachable |= reachable << x;
            if (reachable[goal]) return true;
        }
        return false;
    }
};
