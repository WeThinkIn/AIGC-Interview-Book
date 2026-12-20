class Solution {
    public int kthSmallest(TreeNode root, int k) {
        Deque<TreeNode> path = new ArrayDeque<>();
        while (root != null || !path.isEmpty()) {
            while (root != null) {
                path.push(root);
                root = root.left;
            }
            root = path.pop();
            if (--k == 0)
                return root.val;
            root = root.right;
        }
        throw new IllegalArgumentException();
    }
}
