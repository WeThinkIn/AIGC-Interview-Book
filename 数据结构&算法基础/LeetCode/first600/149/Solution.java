class Solution {
    private int gcd(int x, int y) {
        while (y != 0) {
            int t = x % y;
            x = y;
            y = t;
        }
        return x;
    }
    public int maxPoints(int[][] points) {
        int n = points.length, best = 0;
        for (int i = 0; i < n && best < n - i; i++) {
            Map<Long, Integer> count = new HashMap<>();
            int same = 0;
            for (int j = i + 1; j < n; j++) {
                int x = points[j][0] - points[i][0], y = points[j][1] - points[i][1];
                int d = gcd(Math.abs(x), Math.abs(y));
                x /= d;
                y /= d;
                if (x < 0 || (x == 0 && y < 0)) {
                    x = -x;
                    y = -y;
                }
                same = Math.max(same, count.merge(100000L * x + y, 1, Integer::sum));
            }
            best = Math.max(best, same + 1);
        }
        return best;
    }
}
