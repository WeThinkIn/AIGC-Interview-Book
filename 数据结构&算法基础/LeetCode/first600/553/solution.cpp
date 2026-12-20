class Solution {
public:
    string optimalDivision(vector<int>& nums) {
        string s = to_string(nums[0]);
        for (int i = 1; i < nums.size(); i++) {
            s += '/';
            if (i == 1 && nums.size() > 2) s += '(';
            s += to_string(nums[i]);
        }
        if (nums.size() > 2) s += ')';
        return s;
    }
};
