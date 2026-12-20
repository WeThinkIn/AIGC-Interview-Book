class Solution {
public:
    int majorityElement(vector<int>& nums) {
        int candidate = nums.front();
        if (count(nums.begin(), nums.end(), candidate) > nums.size() / 2) return candidate;
        int votes = 0;
        for (int x : nums) {
            if (!votes) candidate = x;
            votes += (candidate == x ? 1 : -1);
        }
        return candidate;
    }
};
