class Solution {
    public int maxArea(int[] height) {
        int l = 0, r = height.length - 1, best = 0;
        while (l < r) {
            int h = Math.min(height[l], height[r]);
            best = Math.max(best, h * (r - l));
            while (l < r && height[l] <= h) ++l;
            while (l < r && height[r] <= h) --r;
        }
        return best;
    }
}
