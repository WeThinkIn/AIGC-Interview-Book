class Solution {
    public int kthSmallest(TreeNode root, int k) {
        int remaining = k, result = 0, open = 0;
        while (root != null) {
            if (root.left != null) {
                TreeNode pred = root.left;
                while (pred.right != null && pred.right != root)
                    pred = pred.right;
                if (pred.right == null) {
                    pred.right = root;
                    ++open;
                    root = root.left;
                    continue;
                }
                pred.right = null;
                --open;
            }
            if (remaining > 0 && --remaining == 0) result = root.val;
            if (remaining == 0 && open == 0) return result;
            root = root.right;
        }
        return result;
    }
}
