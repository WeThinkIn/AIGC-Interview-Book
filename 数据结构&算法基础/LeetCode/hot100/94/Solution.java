class Solution {
    public List<Integer> inorderTraversal(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        while (root != null) {
            if (root.left == null) {
                out.add(root.val);
                root = root.right;
            } else {
                TreeNode p = root.left;
                while (p.right != null && p.right != root) p = p.right;
                if (p.right == null) {
                    p.right = root;
                    root = root.left;
                } else {
                    p.right = null;
                    out.add(root.val);
                    root = root.right;
                }
            }
        }
        return out;
    }
}
