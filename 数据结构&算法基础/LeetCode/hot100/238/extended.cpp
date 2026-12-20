class Solution {
public:
    vector<int> productExceptSelf(vector<int>& nums) {
        int n = nums.size();
        vector<int> answer(n);
        auto pos = find(nums.begin(), nums.end(), 0);
        if (pos != nums.end()) {
            if (find(pos + 1, nums.end(), 0) != nums.end()) return answer;
            long long product = 1;
            for (auto it = nums.begin(); it != pos; ++it)
                product *= *it;
            for (auto it = pos + 1; it != nums.end(); ++it)
                product *= *it;
            answer[pos - nums.begin()] = product;
            return answer;
        }
        answer[0] = 1;
        for (int i = 1; i < n; ++i)
            answer[i] = answer[i - 1] * nums[i - 1];
        int suffix = 1;
        for (int i = n - 1; i > 0; --i) {
            suffix *= nums[i];
            answer[i - 1] *= suffix;
        }
        return answer;
    }
};
