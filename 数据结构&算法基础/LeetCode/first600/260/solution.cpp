class Solution {
public:
    vector<int> singleNumber(vector<int>& nums) {
        unsigned bits = 0;
        for (int x : nums)
            bits ^= x;
        unsigned low = bits & -bits;
        int a = 0, b = 0;
        for (int x : nums)
            if (x & low)
                a ^= x;
            else
                b ^= x;
        return {a, b};
    }
};
