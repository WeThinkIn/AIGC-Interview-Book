class Solution {
    private int dfs(TreeNode p, Map<Integer, Integer> count) {
        if (p == null) return 0;
        int sum = p.val + dfs(p.left, count) + dfs(p.right, count);
        count.merge(sum, 1, Integer::sum);
        return sum;
    }
    public int[] findFrequentTreeSum(TreeNode root) {
        Map<Integer, Integer> count = new HashMap<>();
        dfs(root, count);
        int best = 0;
        for (int x : count.values())
            best = Math.max(best, x);
        int size = 0;
        for (int x : count.values())
            if (x == best) size++;
        int[] out = new int[size];
        int k = 0;
        for (var p : count.entrySet())
            if (p.getValue() == best) out[k++] = p.getKey();
        return out;
    }
}
