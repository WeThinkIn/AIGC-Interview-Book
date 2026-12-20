class Solution {
    public int leastBricks(List<List<Integer>> wall) {
        Map<Integer, Integer> count = new HashMap<>();
        int best = 0;
        for (var row : wall) {
            int p = 0;
            for (int i = 0; i + 1 < row.size(); i++) {
                p += row.get(i);
                best = Math.max(best, count.merge(p, 1, Integer::sum));
            }
        }
        return wall.size() - best;
    }
}
