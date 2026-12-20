class Solution {
    private long[] keys = new long[2048];
    private boolean[] used = new boolean[2048];
    private int[] counts = new int[2048];
    private int slot(long x) {
        long y = x * 0x9e3779b97f4a7c15L;
        int i = (int) (y >>> 53);
        while (used[i] && keys[i] != x)
            i = (i + 1) & 2047;
        return i;
    }
    private int paths(TreeNode node, long total, int goal) {
        if (node == null) return 0;
        total += node.val;
        int answer = counts[slot(total - goal)];
        int i = slot(total);
        keys[i] = total;
        used[i] = true;
        counts[i]++;
        answer += paths(node.left, total, goal) + paths(node.right, total, goal);
        counts[i]--;
        return answer;
    }
    public int pathSum(TreeNode root, int targetSum) {
        Arrays.fill(used, false);
        Arrays.fill(counts, 0);
        used[0] = true;
        keys[0] = 0;
        counts[0] = 1;
        return paths(root, 0L, targetSum);
    }
}
