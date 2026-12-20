class Solution {
public:
    int maxProduct(vector<int>& nums) {
        int n = nums.size(), left = 1, right = 1, answer = nums[0];
        for (int i = 0; i < n; i++) {
            if (left == 0) left = 1;
            if (right == 0) right = 1;
            left *= nums[i];
            right *= nums[n - 1 - i];
            answer = max(answer, max(left, right));
        }
        return answer;
    }
};
