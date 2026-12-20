class Solution {
    public int maxArea(int[] height) {
        int i = 0, j = height.length - 1, area = 0;
        while (i < j) {
            int width = j - i;
            if (height[i] <= height[j])
                area = Math.max(area, width * height[i++]);
            else
                area = Math.max(area, width * height[j--]);
        }
        return area;
    }
}
