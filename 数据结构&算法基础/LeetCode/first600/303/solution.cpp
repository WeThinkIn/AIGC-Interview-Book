class NumArray {
    vector<long long> prefix;

public:
    NumArray(vector<int>& nums) : prefix(nums.size() + 1) {
        for (int i = 0; i < nums.size(); i++)
            prefix[i + 1] = prefix[i] + nums[i];
    }
    int sumRange(int left, int right) {
        return prefix[right + 1] - prefix[left];
    }
};
