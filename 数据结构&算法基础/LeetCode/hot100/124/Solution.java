class Solution {
    private int gain(TreeNode p, int[] best) {
        if (p == null)
            return 0;
        int a = Math.max(0, gain(p.left, best)), b = Math.max(0, gain(p.right, best));
        best[0] = Math.max(best[0], p.val + a + b);
        return p.val + Math.max(a, b);
    }
    public int maxPathSum(TreeNode root) {
        int[] best = {Integer.MIN_VALUE};
        gain(root, best);
        return best[0];
    }
}
