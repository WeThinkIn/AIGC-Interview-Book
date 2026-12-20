class Solution {
    public int numSquares(int n) {
        while (n % 4 == 0)
            n /= 4;
        int lo = 1, hi = (int) Math.sqrt(n);
        if (hi * hi == n) return 1;
        if (n % 8 == 7) return 4;
        while (lo <= hi) {
            int total = lo * lo + hi * hi;
            if (total == n) return 2;
            if (total < n)
                ++lo;
            else
                --hi;
        }
        return 3;
    }
}
