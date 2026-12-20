class Solution {
    public String nearestPalindromic(String n) {
        int len = n.length();
        long x = Long.parseLong(n), prefix = Long.parseLong(n.substring(0, (len + 1) / 2));
        long scale = 1;
        for (int i = 0; i < len; i++)
            scale *= 10;
        long best = scale / 10 - 1;
        for (int delta = -1; delta <= 2; delta++) {
            long v = prefix + delta;
            if (delta == 2)
                v = scale + 1;
            else {
                long tail = len % 2 == 1 ? v / 10 : v;
                while (tail > 0) {
                    v = v * 10 + tail % 10;
                    tail /= 10;
                }
            }
            if (v == x) continue;
            long d = Math.abs(v - x), old = Math.abs(best - x);
            if (d < old || (d == old && v < best)) best = v;
        }
        return Long.toString(best);
    }
}
