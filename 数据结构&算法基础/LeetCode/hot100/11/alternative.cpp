class Solution {
public:
    int maxArea(vector<int>& height) {
        int i = 0, j = height.size() - 1, area = 0;
        while (i < j) {
            int width = j - i;
            if (height[i] <= height[j])
                area = max(area, width * height[i++]);
            else
                area = max(area, width * height[j--]);
        }
        return area;
    }
};
