class Solution {
public:
    int jump(vector<int>& nums) {
        int end = 0, reach = 0, steps = 0, n = nums.size();
        for (int i = 0; i < n - 1; i++) {
            reach = max(reach, i + nums[i]);
            if (i == end) {
                steps++;
                end = reach;
                if (end >= n - 1) break;
            }
        }
        return steps;
    }
};
