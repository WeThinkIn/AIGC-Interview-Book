class Solution {
    public int getMinimumDifference(TreeNode root) {
        int prev = 0, best = Integer.MAX_VALUE;
        boolean first = true;
        while (root != null) {
            if (root.left != null) {
                TreeNode p = root.left;
                while (p.right != null && p.right != root)
                    p = p.right;
                if (p.right == null) {
                    p.right = root;
                    root = root.left;
                    continue;
                }
                p.right = null;
            }
            if (!first) best = Math.min(best, root.val - prev);
            prev = root.val;
            first = false;
            root = root.right;
        }
        return best;
    }
}
