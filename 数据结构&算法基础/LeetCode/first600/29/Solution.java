class Solution {
    public int divide(int dividend, int divisor) {
        if (dividend == Integer.MIN_VALUE && divisor == -1)
            return Integer.MAX_VALUE;
        boolean positive = (dividend < 0) == (divisor < 0);
        int left = dividend > 0 ? -dividend : dividend;
        int unit = divisor > 0 ? -divisor : divisor;
        int step = -1, ans = 0;
        while (unit >= -1073741824 && unit + unit >= left) {
            unit += unit;
            step += step;
        }
        while (true) {
            if (left <= unit) {
                left -= unit;
                ans += step;
            }
            if (step == -1)
                break;
            unit = unit >> 1;
            step = step >> 1;
        }
        return positive ? -ans : ans;
    }
}
