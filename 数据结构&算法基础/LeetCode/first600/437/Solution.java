class Solution {
    private int visit(TreeNode p, long sum, int target, Map<Long, Integer> count) {
        if (p == null)
            return 0;
        sum += p.val;
        int ans = count.getOrDefault(sum - target, 0);
        count.merge(sum, 1, Integer::sum);
        ans += visit(p.left, sum, target, count);
        ans += visit(p.right, sum, target, count);
        int v = count.get(sum) - 1;
        if (v == 0)
            count.remove(sum);
        else
            count.put(sum, v);
        return ans;
    }
    public int pathSum(TreeNode root, int targetSum) {
        Map<Long, Integer> count = new HashMap<>();
        count.put(0L, 1);
        return visit(root, 0L, targetSum, count);
    }
}
