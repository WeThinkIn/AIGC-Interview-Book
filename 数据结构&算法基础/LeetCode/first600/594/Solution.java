class Solution {
    public int findLHS(int[] nums) {
        Map<Integer, Integer> count = new HashMap<>();
        for (int x : nums)
            count.merge(x, 1, Integer::sum);
        int best = 0;
        for (var e : count.entrySet()) {
            Integer v = count.get(e.getKey() + 1);
            if (v != null) best = Math.max(best, e.getValue() + v);
        }
        return best;
    }
}
