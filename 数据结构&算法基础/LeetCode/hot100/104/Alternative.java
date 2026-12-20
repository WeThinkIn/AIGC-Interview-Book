class Solution {
    private int visit(TreeNode node, int depth, int budget) {
        while (node != null) {
            if (node.left != null && node.right != null) {
                if (budget == 0) return remaining(node, depth);
                return Math.max(visit(node.left, depth + 1, budget - 1),
                    visit(node.right, depth + 1, budget - 1));
            }
            ++depth;
            node = node.left != null ? node.left : node.right;
        }
        return depth;
    }
    private int remaining(TreeNode node, int depth) {
        TreeNode[] deferred = new TreeNode[16];
        int[] levels = new int[16];
        int used = 0, best = depth;
        while (node != null || used > 0) {
            if (node == null) {
                node = deferred[--used];
                depth = levels[used];
            }
            best = Math.max(best, ++depth);
            if (node.left != null && node.right != null) {
                if (used == deferred.length) {
                    deferred = Arrays.copyOf(deferred, used * 2);
                    levels = Arrays.copyOf(levels, used * 2);
                }
                deferred[used] = node.right;
                levels[used++] = depth;
            }
            node = node.left != null ? node.left : node.right;
        }
        return best;
    }
    public int maxDepth(TreeNode root) {
        return visit(root, 0, 128);
    }
}
