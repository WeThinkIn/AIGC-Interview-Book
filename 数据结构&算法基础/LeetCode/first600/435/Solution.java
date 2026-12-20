class Solution {
    public int eraseOverlapIntervals(int[][] intervals) {
        Arrays.sort(intervals, (a, b) -> Integer.compare(a[1], b[1]));
        int end = Integer.MIN_VALUE, ans = 0;
        for (int[] p : intervals)
            if (p[0] < end)
                ans++;
            else
                end = p[1];
        return ans;
    }
}
