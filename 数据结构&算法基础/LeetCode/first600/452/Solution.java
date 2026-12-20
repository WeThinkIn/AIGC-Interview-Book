class Solution {
    public int findMinArrowShots(int[][] points) {
        Arrays.sort(points, (a, b) -> Integer.compare(a[1], b[1]));
        int arrows = 0, end = 0;
        for (int[] p : points)
            if (arrows == 0 || p[0] > end) {
                arrows++;
                end = p[1];
            }
        return arrows;
    }
}
