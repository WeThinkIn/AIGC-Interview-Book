class Solution {
    public TreeNode lowestCommonAncestor(TreeNode root, TreeNode p, TreeNode q) {
        TreeNode[] path = new TreeNode[32];
        TreeNode done = null;
        int top = 0, candidate = -1;
        while (root != null || top != 0) {
            if (root != null) {
                if (root == p || root == q) {
                    if (candidate >= 0) return path[candidate];
                    candidate = top;
                }
                if (top == path.length) path = Arrays.copyOf(path, 2 * top);
                path[top++] = root;
                root = root.left;
            } else {
                TreeNode x = path[top - 1];
                if (x.right != null && done != x.right) {
                    root = x.right;
                    continue;
                }
                done = x;
                if (candidate == --top) --candidate;
            }
        }
        return null;
    }
}
