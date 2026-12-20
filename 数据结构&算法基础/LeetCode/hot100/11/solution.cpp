class Solution {
public:
    int maxArea(vector<int>& height) {
        int l = 0, r = height.size() - 1, best = 0;
        while (l < r) {
            int h = min(height[l], height[r]);
            best = max(best, h * (r - l));
            while (l < r && height[l] <= h) ++l;
            while (l < r && height[r] <= h) --r;
        }
        return best;
    }
};
