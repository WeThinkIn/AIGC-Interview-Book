class Solution {
public:
    int findMaxConsecutiveOnes(vector<int>& nums) {
        int last = -1, left = 0, best = 0;
        for (int i = 0; i < nums.size(); i++) {
            if (nums[i] == 0) {
                left = last + 1;
                last = i;
            }
            best = max(best, i - left + 1);
        }
        return best;
    }
};
