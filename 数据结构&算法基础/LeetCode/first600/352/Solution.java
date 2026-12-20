class SummaryRanges {
    private final TreeMap<Integer, Integer> ranges = new TreeMap<>();
    public void addNum(int x) {
        var lo = ranges.floorEntry(x);
        if (lo != null && lo.getValue() >= x) return;
        var hi = ranges.higherEntry(x);
        int l = x, r = x;
        if (lo != null && lo.getValue() == x - 1) l = lo.getKey();
        if (hi != null && hi.getKey() == x + 1) {
            r = hi.getValue();
            ranges.remove(hi.getKey());
        }
        ranges.put(l, r);
    }
    public int[][] getIntervals() {
        int[][] out = new int[ranges.size()][2];
        int i = 0;
        for (var p : ranges.entrySet()) {
            out[i][0] = p.getKey();
            out[i++][1] = p.getValue();
        }
        return out;
    }
}
