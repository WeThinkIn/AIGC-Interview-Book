class Solution {
    public int maxPathSum(TreeNode root) {
        TreeNode[] nodes = new TreeNode[16];
        int[] left = new int[16];
        byte[] phase = new byte[16];
        int top = 0, best = Integer.MIN_VALUE, gain = 0;
        nodes[0] = root;
        while (top >= 0) {
            TreeNode p = nodes[top];
            if (phase[top] == 2) {
                int right = p.right == null ? 0 : gain;
                best = Math.max(best, p.val + left[top] + right);
                gain = Math.max(0, p.val + Math.max(left[top], right));
                --top;
                continue;
            }
            TreeNode next;
            if (phase[top]++ == 0)
                next = p.left;
            else {
                left[top] = p.left == null ? 0 : gain;
                next = p.right;
            }
            if (next != null) {
                if (++top == nodes.length) {
                    nodes = Arrays.copyOf(nodes, 2 * top);
                    left = Arrays.copyOf(left, 2 * top);
                    phase = Arrays.copyOf(phase, 2 * top);
                }
                nodes[top] = next;
                phase[top] = 0;
            }
        }
        return best;
    }
}
