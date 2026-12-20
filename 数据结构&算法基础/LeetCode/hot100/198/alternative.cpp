class Solution {
public:
    int rob(vector<int>& nums) {
        int gain = 0, best = 0;
        for (int x : nums) {
            gain = max(0, x - gain);
            best += gain;
        }
        return best;
    }
};
