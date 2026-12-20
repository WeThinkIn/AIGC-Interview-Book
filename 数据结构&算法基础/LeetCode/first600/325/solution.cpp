class Solution {
public:
    int maxSubArrayLen(vector<int>& nums, int k) {
        unordered_map<long long, int> first{{0, -1}};
        long long s = 0;
        int ans = 0;
        for (int i = 0; i < nums.size(); i++) {
            s += nums[i];
            auto p = first.find(s - k);
            if (p != first.end()) ans = max(ans, i - p->second);
            first.emplace(s, i);
        }
        return ans;
    }
};
