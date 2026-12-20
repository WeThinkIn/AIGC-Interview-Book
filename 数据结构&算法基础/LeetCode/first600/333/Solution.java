class Solution {
    private long[] dfs(TreeNode p, int[] best) {
        if (p == null) return new long[] {Long.MAX_VALUE, Long.MIN_VALUE, 0};
        long[] l = dfs(p.left, best), r = dfs(p.right, best);
        if (l[2] < 0 || r[2] < 0 || l[1] >= p.val || r[0] <= p.val) return new long[] {0, 0, -1};
        int count = (int) (l[2] + r[2] + 1);
        best[0] = Math.max(best[0], count);
        return new long[] {Math.min(l[0], p.val), Math.max(r[1], p.val), count};
    }
    public int largestBSTSubtree(TreeNode root) {
        int[] best = new int[1];
        dfs(root, best);
        return best[0];
    }
}
