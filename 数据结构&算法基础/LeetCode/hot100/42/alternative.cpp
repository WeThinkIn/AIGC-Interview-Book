class Solution {
public:
    int trap(vector<int>& height) {
        int n = height.size();
        int peak = 0;
        for (int i = 1; i < n; i++)
            if (height[i] > height[peak]) peak = i;
        int level = 0, water = 0;
        for (int i = 0; i < peak; i++) {
            if (height[i] > level)
                level = height[i];
            else
                water += level - height[i];
        }
        level = 0;
        for (int i = n - 1; i > peak; i--) {
            if (height[i] > level)
                level = height[i];
            else
                water += level - height[i];
        }
        return water;
    }
};
