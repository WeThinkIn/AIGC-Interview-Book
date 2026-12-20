class Solution {
    public int kthSmallest(TreeNode root, int k) {
        TreeNode[] stack = new TreeNode[32];
        int top = 0;
        while (root != null || top != 0) {
            while (root != null) {
                if (top == stack.length) stack = Arrays.copyOf(stack, 2 * top);
                stack[top++] = root;
                root = root.left;
            }
            TreeNode current = stack[--top];
            if (--k == 0) return current.val;
            root = current.right;
        }
        throw new IllegalArgumentException("Invalid rank");
    }
}
