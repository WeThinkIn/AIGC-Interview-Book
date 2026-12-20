class Solution {
    public int sumOfLeftLeaves(TreeNode root) {
        if (root == null) return 0;
        TreeNode p = root.left;
        int left = p != null && p.left == null && p.right == null ? p.val : sumOfLeftLeaves(p);
        return left + sumOfLeftLeaves(root.right);
    }
}
