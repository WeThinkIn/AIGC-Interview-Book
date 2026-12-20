class Solution {
public:
    int lengthOfLIS(vector<int>& nums) {
        vector<int> tail;
        tail.reserve(nums.size());
        for (int x : nums) {
            auto p = lower_bound(tail.begin(), tail.end(), x);
            if (p == tail.end())
                tail.push_back(x);
            else
                *p = x;
        }
        return tail.size();
    }
};
