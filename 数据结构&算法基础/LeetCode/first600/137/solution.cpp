class Solution {
public:
    int singleNumber(vector<int>& nums) {
        int once = 0, twice = 0;
        for (int x : nums) {
            once = (once ^ x) & ~twice;
            twice = (twice ^ x) & ~once;
        }
        return once;
    }
};
