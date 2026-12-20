class Solution {
    private boolean test(TreeNode p, int[] count) {
        if (p == null) return true;
        boolean a = test(p.left, count), b = test(p.right, count);
        if (!a || !b || (p.left != null && p.left.val != p.val)
            || (p.right != null && p.right.val != p.val))
            return false;
        count[0]++;
        return true;
    }
    public int countUnivalSubtrees(TreeNode root) {
        int[] count = {0};
        test(root, count);
        return count[0];
    }
}
