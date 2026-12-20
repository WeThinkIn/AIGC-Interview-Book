class Solution {
    public void recoverTree(TreeNode root) {
        TreeNode first = null, last = null, prev = null;
        while (root != null) {
            if (root.left != null) {
                TreeNode tail = root.left;
                while (tail.right != null && tail.right != root) tail = tail.right;
                if (tail.right == null) {
                    tail.right = root;
                    root = root.left;
                    continue;
                }
                tail.right = null;
            }
            if (prev != null && prev.val > root.val) {
                if (first == null)
                    first = prev;
                last = root;
            }
            prev = root;
            root = root.right;
        }
        if (first != null) {
            int v = first.val;
            first.val = last.val;
            last.val = v;
        }
    }
}
