class Solution {
public:
    int trap(vector<int>& height) {
        int l = 0, r = height.size() - 1, left = 0, right = 0, total = 0;
        while (l < r) {
            if (height[l] <= height[r]) {
                left = max(left, height[l]);
                total += left - height[l++];
            } else {
                right = max(right, height[r]);
                total += right - height[r--];
            }
        }
        return total;
    }
};
