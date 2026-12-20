class Solution {
    public int[] findRightInterval(int[][] intervals) {
        int n = intervals.length;
        long[] starts = new long[n];
        for (int i = 0; i < n; i++)
            starts[i] = ((long) intervals[i][0] << 32) | i;
        Arrays.sort(starts);
        int[] ans = new int[n];
        for (int i = 0; i < n; i++) {
            int p = Arrays.binarySearch(starts, (long) intervals[i][1] << 32);
            if (p < 0) p = ~p;
            ans[i] = p < n ? (int) starts[p] : -1;
        }
        return ans;
    }
}
