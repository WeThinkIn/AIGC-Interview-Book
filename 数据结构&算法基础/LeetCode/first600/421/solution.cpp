class Solution {
public:
    int findMaximumXOR(vector<int>& nums) {
        int ans = 0, mask = 0;
        unordered_set<int> seen;
        seen.reserve(nums.size());
        for (int bit = 30; bit >= 0; bit--) {
            mask |= 1 << bit;
            int candidate = ans | (1 << bit);
            seen.clear();
            for (int x : nums) {
                int value = x & mask;
                if (seen.count(value ^ candidate)) {
                    ans = candidate;
                    break;
                }
                seen.insert(value);
            }
        }
        return ans;
    }
};
