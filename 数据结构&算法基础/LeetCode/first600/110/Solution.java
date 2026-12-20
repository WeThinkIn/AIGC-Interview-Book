class Solution {
    int depth(TreeNode p) {
        if (p == null)
            return 0;
        int a = depth(p.left);
        if (a < 0)
            return -1;
        int b = depth(p.right);
        if (b < 0 || Math.abs(a - b) > 1)
            return -1;
        return 1 + Math.max(a, b);
    }
    public boolean isBalanced(TreeNode root) {
        return depth(root) >= 0;
    }
}
