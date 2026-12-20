class Solution {
    public int[][] insert(int[][] intervals, int[] newInterval) {
        int n = intervals.length, i = 0, pos = 0, a = newInterval[0], b = newInterval[1];
        int[][] out = new int[n + 1][];
        while (i < n && intervals[i][1] < a) out[pos++] = intervals[i++];
        while (i < n && intervals[i][0] <= b) {
            a = Math.min(a, intervals[i][0]);
            b = Math.max(b, intervals[i][1]);
            i++;
        }
        out[pos++] = new int[] {a, b};
        while (i < n) out[pos++] = intervals[i++];
        return Arrays.copyOf(out, pos);
    }
}
