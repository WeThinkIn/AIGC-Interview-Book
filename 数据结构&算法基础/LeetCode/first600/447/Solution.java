class Solution {
    public int numberOfBoomerangs(int[][] points) {
        int ans = 0;
        Map<Integer, Integer> count = new HashMap<>();
        for (int[] p : points) {
            count.clear();
            for (int[] q : points) {
                int x = q[0] - p[0], y = q[1] - p[1], d = x * x + y * y;
                int k = count.getOrDefault(d, 0);
                ans += 2 * k;
                count.put(d, k + 1);
            }
        }
        return ans;
    }
}
