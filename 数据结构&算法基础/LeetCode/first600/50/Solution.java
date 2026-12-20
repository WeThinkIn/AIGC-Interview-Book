class Solution {
    public double myPow(double x, int n) {
        long e = n;
        if (e < 0) {
            x = 1 / x;
            e = -e;
        }
        double value = 1;
        while (e > 0) {
            if ((e & 1) != 0)
                value *= x;
            e >>= 1;
            if (e != 0)
                x *= x;
        }
        return value;
    }
}
