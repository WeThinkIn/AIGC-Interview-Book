class Solution {
public:
    int singleNumber(vector<int>& nums) {
        int value = 0;
        for (int x : nums) value ^= x;
        return value;
    }
};
