class Solution {
    public TreeNode upsideDownBinaryTree(TreeNode root) {
        TreeNode parent = null;
        TreeNode sibling = null;
        while (root != null) {
            TreeNode next = root.left;
            root.left = sibling;
            sibling = root.right;
            root.right = parent;
            parent = root;
            root = next;
        }
        return parent;
    }
}
