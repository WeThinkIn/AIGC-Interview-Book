class Solution {
    private long key(int x, int y) {
        return ((long) x << 32) | (y & 0xffffffffL);
    }
    public boolean isRectangleCover(int[][] rectangles) {
        Set<Long> odd = new HashSet<>();
        long area = 0;
        int l = Integer.MAX_VALUE, b = l, r = Integer.MIN_VALUE, t = r;
        for (int[] v : rectangles) {
            l = Math.min(l, v[0]);
            b = Math.min(b, v[1]);
            r = Math.max(r, v[2]);
            t = Math.max(t, v[3]);
            area += (long) (v[2] - v[0]) * (v[3] - v[1]);
            for (int i = 0; i < 4; i += 2)
                for (int j = 1; j < 4; j += 2) {
                    long k = key(v[i], v[j]);
                    if (!odd.add(k)) odd.remove(k);
                }
        }
        return area == (long) (r - l) * (t - b) && odd.size() == 4 && odd.contains(key(l, b))
            && odd.contains(key(l, t)) && odd.contains(key(r, b)) && odd.contains(key(r, t));
    }
}
