class Solution {
    public TreeNode buildTree(int[] preorder, int[] inorder) {
        if (preorder.length == 0)
            return null;
        TreeNode root = new TreeNode(preorder[0]);
        Deque<TreeNode> stack = new ArrayDeque<>();
        stack.push(root);
        int j = 0;
        for (int i = 1; i < preorder.length; i++) {
            TreeNode parent = stack.peek(), child = new TreeNode(preorder[i]);
            if (parent.val != inorder[j])
                parent.left = child;
            else {
                while (!stack.isEmpty() && stack.peek().val == inorder[j]) {
                    parent = stack.pop();
                    j++;
                }
                parent.right = child;
            }
            stack.push(child);
        }
        return root;
    }
}
