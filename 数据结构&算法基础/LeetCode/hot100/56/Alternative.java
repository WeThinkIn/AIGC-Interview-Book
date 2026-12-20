class Solution {
    public int[][] merge(int[][] intervals) {
        int upper = 0;
        for (int[] r : intervals)
            upper = Math.max(upper, r[0]);
        int[] far = new int[upper + 1];
        Arrays.fill(far, -1);
        for (int[] r : intervals)
            far[r[0]] = Math.max(far[r[0]], r[1]);
        List<int[]> out = new ArrayList<>();
        int[] last = null;
        for (int i = 0; i <= upper; i++) {
            if (far[i] < 0) continue;
            if (last == null || last[1] < i) {
                last = new int[] {i, far[i]};
                out.add(last);
            } else
                last[1] = Math.max(last[1], far[i]);
        }
        return out.toArray(new int[out.size()][]);
    }
}
