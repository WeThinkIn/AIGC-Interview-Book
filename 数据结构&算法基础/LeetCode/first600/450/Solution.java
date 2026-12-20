class Solution {
    public TreeNode deleteNode(TreeNode root, int key) {
        TreeNode prev = null;
        TreeNode p = root;
        while (p != null && p.val != key) {
            prev = p;
            p = key < p.val ? p.left : p.right;
        }
        if (p == null) return root;
        if (p.left != null && p.right != null) {
            TreeNode target = p;
            prev = p;
            p = p.right;
            while (p.left != null) {
                prev = p;
                p = p.left;
            }
            target.val = p.val;
        }
        TreeNode child = p.left != null ? p.left : p.right;
        if (prev == null) return child;
        if (prev.left == p)
            prev.left = child;
        else
            prev.right = child;
        return root;
    }
}
