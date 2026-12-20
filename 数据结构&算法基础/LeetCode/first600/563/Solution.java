class Solution {
    private int sum(TreeNode p, int[] ans) {
        if (p == null) return 0;
        int left = sum(p.left, ans), right = sum(p.right, ans);
        ans[0] += Math.abs(left - right);
        return p.val + left + right;
    }
    public int findTilt(TreeNode root) {
        int[] ans = new int[1];
        sum(root, ans);
        return ans[0];
    }
}
