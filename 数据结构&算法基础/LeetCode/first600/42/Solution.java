class Solution {
    public int trap(int[] height) {
        int l = 0, r = height.length - 1, left = 0, right = 0, total = 0;
        while (l < r) {
            if (height[l] <= height[r]) {
                left = Math.max(left, height[l]);
                total += left - height[l++];
            } else {
                right = Math.max(right, height[r]);
                total += right - height[r--];
            }
        }
        return total;
    }
}
