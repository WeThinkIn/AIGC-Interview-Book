class Solution {
public:
    int rob(vector<int>& nums) {
        int prev = 0, best = 0;
        for (int x : nums) {
            int next = max(best, prev + x);
            prev = best;
            best = next;
        }
        return best;
    }
};
