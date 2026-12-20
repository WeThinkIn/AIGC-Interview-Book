class Solution {
    private static class Frame {
        TreeNode node;
        int stage, left, right;
        Frame(TreeNode node) {
            this.node = node;
        }
    }
    public int diameterOfBinaryTree(TreeNode root) {
        if (root == null) return 0;
        int best = 0;
        Deque<Frame> path = new ArrayDeque<>();
        path.push(new Frame(root));
        while (!path.isEmpty()) {
            Frame f = path.peek();
            if (f.stage == 0) {
                ++f.stage;
                if (f.node.left != null) path.push(new Frame(f.node.left));
            } else if (f.stage == 1) {
                ++f.stage;
                if (f.node.right != null) path.push(new Frame(f.node.right));
            } else {
                best = Math.max(best, f.left + f.right);
                int height = 1 + Math.max(f.left, f.right);
                path.pop();
                if (!path.isEmpty()) {
                    Frame parent = path.peek();
                    if (parent.stage == 1)
                        parent.left = height;
                    else
                        parent.right = height;
                }
            }
        }
        return best;
    }
}
