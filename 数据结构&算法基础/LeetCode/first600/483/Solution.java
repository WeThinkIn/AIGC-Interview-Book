class Solution {
    public String smallestGoodBase(String n) {
        long x = Long.parseLong(n);
        for (int len = 60; len >= 3; len--) {
            long l = 2, r = Math.min(x - 1, 1L << ((60 + len - 2) / (len - 1)));
            while (l <= r) {
                long mid = l + (r - l) / 2, total = 1;
                for (int j = 1; j < len; j++) {
                    if (total > (x - 1) / mid) {
                        total = x + 1;
                        break;
                    }
                    total = total * mid + 1;
                }
                if (total == x) return Long.toString(mid);
                if (total < x)
                    l = mid + 1;
                else
                    r = mid - 1;
            }
        }
        return Long.toString(x - 1);
    }
}
