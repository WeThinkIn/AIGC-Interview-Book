class Solution {
public:
    bool checkSubarraySum(vector<int>& nums, int k) {
        unordered_map<int, int> first{{0, -1}};
        long long r = 0;
        for (int i = 0; i < nums.size(); i++) {
            r = (r + nums[i]) % k;
            auto [it, fresh] = first.emplace((int)r, i);
            if (!fresh && i - it->second >= 2) return true;
        }
        return false;
    }
};
