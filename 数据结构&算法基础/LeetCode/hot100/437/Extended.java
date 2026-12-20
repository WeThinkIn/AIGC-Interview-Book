class Solution {
    private final int[] head = new int[1024];
    private final long[] key = new long[1002];
    private final int[] next = new int[1002];
    private final int[] count = new int[1002];

    private int bucket(long x) {
        return (int) ((x * 0x9e3779b97f4a7c15L) >>> 54);
    }

    private int frequency(long x) {
        for (int i = head[bucket(x)]; i != 0; i = next[i]) {
            if (key[i] == x) return count[i];
        }
        return 0;
    }

    private int visit(TreeNode node, int i, long sum, int target) {
        sum += node.val;
        int paths = frequency(sum - target);
        int b = bucket(sum), old = head[b];
        key[i] = sum;
        count[i] = (target == 0 ? paths : frequency(sum)) + 1;
        next[i] = (old != 0 && key[old] == sum) ? next[old] : old;
        head[b] = i;
        if (node.left != null) paths += visit(node.left, i + 1, sum, target);
        if (node.right != null) paths += visit(node.right, i + 1, sum, target);
        head[b] = old;
        return paths;
    }

    public int pathSum(TreeNode root, int targetSum) {
        if (root == null) return 0;
        head[0] = 1;
        count[1] = 1;
        return visit(root, 2, 0L, targetSum);
    }
}
