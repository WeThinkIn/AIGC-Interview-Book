class Solution {
    private boolean valid(TreeNode node, long low, long high, int limit) {
        while (node != null) {
            int value = node.val;
            if (value <= low || value >= high) return false;
            if (node.left == null) {
                low = value;
                node = node.right;
            } else if (node.right == null) {
                high = value;
                node = node.left;
            } else {
                if (limit == 0) return iterative(node, low, high);
                if (!valid(node.left, low, value, limit - 1)) return false;
                low = value;
                node = node.right;
            }
        }
        return true;
    }
    private static class Bound {
        TreeNode node;
        long low, high;
        Bound(TreeNode n, long lo, long hi) {
            node = n;
            low = lo;
            high = hi;
        }
    }
    private boolean iterative(TreeNode root, long low, long high) {
        Deque<Bound> todo = new ArrayDeque<>();
        todo.push(new Bound(root, low, high));
        while (!todo.isEmpty()) {
            Bound b = todo.pop();
            int v = b.node.val;
            if (v <= b.low || v >= b.high) return false;
            if (b.node.left != null) todo.push(new Bound(b.node.left, b.low, v));
            if (b.node.right != null) todo.push(new Bound(b.node.right, v, b.high));
        }
        return true;
    }
    public boolean isValidBST(TreeNode root) {
        return valid(root, Long.MIN_VALUE, Long.MAX_VALUE, 128);
    }
}
