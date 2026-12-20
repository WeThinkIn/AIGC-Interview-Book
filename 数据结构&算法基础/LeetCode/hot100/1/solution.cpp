class Solution {
public:
    vector<int> twoSum(vector<int>& nums, int target) {
        unordered_map<int, int> seen;
        seen.reserve(nums.size());
        for (int i = 0; i < nums.size(); ++i) {
            auto pos = seen.find(target - nums[i]);
            if (pos != seen.end()) return {pos->second, i};
            seen[nums[i]] = i;
        }
        return {};
    }
};
