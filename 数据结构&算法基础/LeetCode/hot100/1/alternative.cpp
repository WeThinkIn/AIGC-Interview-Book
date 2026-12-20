class Solution {
public:
    vector<int> twoSum(vector<int>& nums, int target) {
        int size = 4;
        while (size < 2 * nums.size())
            size *= 2;
        vector<int> slots(size, -1);
        int mask = size - 1;
        auto index = [&](int x) {
            unsigned int u = (unsigned int)x * 2654435769u;
            return int((u ^ (u >> 16)) & mask);
        };
        for (int i = 0; i < nums.size(); ++i) {
            int want = target - nums[i];
            int at = index(want);
            while (slots[at] != -1) {
                int j = slots[at];
                if (nums[j] == want) return {j, i};
                at = (at + 1) & mask;
            }
            at = index(nums[i]);
            while (slots[at] != -1 && nums[slots[at]] != nums[i])
                at = (at + 1) & mask;
            slots[at] = i;
        }
        return {};
    }
};
