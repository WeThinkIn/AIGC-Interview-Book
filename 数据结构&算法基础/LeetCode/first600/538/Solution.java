class Solution {
    public TreeNode convertBST(TreeNode root) {
        TreeNode cur = root;
        int total = 0;
        while (cur != null) {
            if (cur.right != null) {
                TreeNode p = cur.right;
                while (p.left != null && p.left != cur)
                    p = p.left;
                if (p.left == null) {
                    p.left = cur;
                    cur = cur.right;
                    continue;
                }
                p.left = null;
            }
            total += cur.val;
            cur.val = total;
            cur = cur.left;
        }
        return root;
    }
}
