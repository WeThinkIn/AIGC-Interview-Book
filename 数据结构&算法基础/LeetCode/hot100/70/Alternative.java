class Solution {
    public int climbStairs(int n) {
        long a = 0, b = 1;
        for (int mask = Integer.highestOneBit(n); mask != 0; mask >>>= 1) {
            long c = a * (2 * b - a), d = a * a + b * b;
            if ((n & mask) != 0) {
                a = d;
                b = c + d;
            } else {
                a = c;
                b = d;
            }
        }
        return (int) b;
    }
}
