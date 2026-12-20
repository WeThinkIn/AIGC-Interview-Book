class Solution {
    public int mySqrt(int x) {
        int lo = 0, hi = Math.min(x, 46340);
        while (lo < hi) {
            int mid = lo + (hi - lo + 1) / 2;
            if (mid <= x / mid)
                lo = mid;
            else
                hi = mid - 1;
        }
        return lo;
    }
}
