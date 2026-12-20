class Solution {
    public int[][] merge(int[][] intervals) {
        Arrays.sort(intervals, (a, b) -> Integer.compare(a[0], b[0]));
        int size = 0;
        for (int[] row : intervals) {
            if (size == 0 || intervals[size - 1][1] < row[0])
                intervals[size++] = row;
            else
                intervals[size - 1][1] = Math.max(intervals[size - 1][1], row[1]);
        }
        return Arrays.copyOf(intervals, size);
    }
}
