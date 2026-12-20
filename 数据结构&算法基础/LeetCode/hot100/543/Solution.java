class Solution {
    private int depth(TreeNode p, int[] best) {
        if (p == null)
            return 0;
        int a = depth(p.left, best), b = depth(p.right, best);
        best[0] = Math.max(best[0], a + b);
        return 1 + Math.max(a, b);
    }
    public int diameterOfBinaryTree(TreeNode root) {
        int[] best = {0};
        depth(root, best);
        return best[0];
    }
}
