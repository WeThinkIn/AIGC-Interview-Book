class Solution {
public:
    int hammingWeight(int n) { return __builtin_popcount(static_cast<unsigned>(n)); }
};
