class Solution {
    public boolean isValidBST(TreeNode root) {
        Deque<TreeNode> path = new ArrayDeque<>();
        long prev = Long.MIN_VALUE;
        while (root != null || !path.isEmpty()) {
            while (root != null) {
                path.push(root);
                root = root.left;
            }
            root = path.pop();
            if (root.val <= prev)
                return false;
            prev = root.val;
            root = root.right;
        }
        return true;
    }
}
