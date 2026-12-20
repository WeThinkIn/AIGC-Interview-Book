class Solution {
    public boolean isConvex(List<List<Integer>> points) {
        int sign = 0, n = points.size();
        for (int i = 0; i < n; i++) {
            var a = points.get(i);
            var b = points.get((i + 1) % n);
            var c = points.get((i + 2) % n);
            long cross = (long) (b.get(0) - a.get(0)) * (c.get(1) - b.get(1))
                - (long) (b.get(1) - a.get(1)) * (c.get(0) - b.get(0));
            if (cross == 0) continue;
            int dir = cross > 0 ? 1 : -1;
            if (sign != 0 && sign != dir) return false;
            sign = dir;
        }
        return true;
    }
}
