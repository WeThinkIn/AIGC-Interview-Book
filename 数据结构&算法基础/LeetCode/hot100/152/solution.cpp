class Solution {
public:
    int maxProduct(vector<int>& nums) {
        int low = 1, high = 1, best = INT_MIN;
        for (int x : nums) {
            int u = low * x, v = high * x;
            low = min(x, min(u, v));
            high = max(x, max(u, v));
            best = max(best, high);
        }
        return best;
    }
};
