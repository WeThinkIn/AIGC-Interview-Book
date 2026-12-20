class Solution {
    public TreeNode buildTree(int[] inorder, int[] postorder) {
        int k = inorder.length - 1;
        if (k < 0)
            return null;
        TreeNode root = new TreeNode(postorder[k]);
        Deque<TreeNode> path = new ArrayDeque<>();
        path.push(root);
        for (int i = k - 1; i >= 0; i--) {
            TreeNode p = path.peek(), child = new TreeNode(postorder[i]);
            if (p.val != inorder[k])
                p.right = child;
            else {
                while (!path.isEmpty() && path.peek().val == inorder[k]) {
                    p = path.pop();
                    k--;
                }
                p.left = child;
            }
            path.push(child);
        }
        return root;
    }
}
