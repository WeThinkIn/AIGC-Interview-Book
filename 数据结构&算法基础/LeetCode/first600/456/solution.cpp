class Solution {
public:
    bool find132pattern(vector<int>& nums) {
        int mid = INT_MIN, top = nums.size();
        for (int i = (int)nums.size() - 1; i >= 0; i--) {
            int x = nums[i];
            if (x < mid) return true;
            while (top < nums.size() && nums[top] < x)
                mid = nums[top++];
            nums[--top] = x;
        }
        return false;
    }
};
