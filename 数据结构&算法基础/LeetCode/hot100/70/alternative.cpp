class Solution {
public:
    int climbStairs(int n) {
        long long a = 0, b = 1;
        int mask = 1;
        while (mask <= n / 2)
            mask <<= 1;
        for (; mask; mask >>= 1) {
            long long c = a * (2 * b - a), d = a * a + b * b;
            if ((n & mask) != 0) {
                a = d;
                b = c + d;
            } else {
                a = c;
                b = d;
            }
        }
        return (int)b;
    }
};
