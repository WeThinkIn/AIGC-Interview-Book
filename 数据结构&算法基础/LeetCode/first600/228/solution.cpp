class Solution {
public:
    vector<string> summaryRanges(vector<int>& nums) {
        vector<string> out;
        for (int i = 0; i < nums.size();) {
            int first = nums[i++];
            while (i < nums.size() && (long long)nums[i] - nums[i - 1] == 1)
                ++i;
            string t = to_string(first);
            if (first != nums[i - 1]) t += "->" + to_string(nums[i - 1]);
            out.push_back(t);
        }
        return out;
    }
};
