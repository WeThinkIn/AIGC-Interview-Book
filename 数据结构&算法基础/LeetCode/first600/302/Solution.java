class Solution {
    private int edge(char[][] image, int lo, int hi, int width, boolean row, boolean first) {
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            boolean black = false;
            for (int j = 0; j < width; j++)
                if ((row ? image[mid][j] : image[j][mid]) == '1') {
                    black = true;
                    break;
                }
            if (black == first)
                hi = mid;
            else
                lo = mid + 1;
        }
        return lo;
    }
    public int minArea(char[][] image, int x, int y) {
        int m = image.length, n = image[0].length;
        return (edge(image, x + 1, m, n, true, false) - edge(image, 0, x, n, true, true))
            * (edge(image, y + 1, n, m, false, false) - edge(image, 0, y, m, false, true));
    }
}
