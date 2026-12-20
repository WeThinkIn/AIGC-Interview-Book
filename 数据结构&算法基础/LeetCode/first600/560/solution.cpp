class Solution {
public:
    int subarraySum(vector<int>& nums, int k) {
        unordered_map<int, int> count;
        count.reserve(nums.size() + 1);
        count[0] = 1;
        int s = 0, ans = 0;
        for (int x : nums) {
            s += x;
            auto pos = count.find(s - k);
            if (pos != count.end()) ans += pos->second;
            ++count[s];
        }
        return ans;
    }
};
