class Solution {
    private static class Part {
        TreeNode node;
        int lo, hi;
        Part(TreeNode node, int lo, int hi) {
            this.node = node;
            this.lo = lo;
            this.hi = hi;
        }
    }
    public TreeNode sortedArrayToBST(int[] nums) {
        if (nums.length == 0) return null;
        TreeNode root = new TreeNode(0);
        Deque<Part> pending = new ArrayDeque<>();
        pending.push(new Part(root, 0, nums.length - 1));
        while (!pending.isEmpty()) {
            Part a = pending.pop();
            int mid = (a.lo + a.hi) / 2;
            TreeNode p = a.node;
            p.val = nums[mid];
            if (a.lo < mid) {
                p.left = new TreeNode(0);
                pending.push(new Part(p.left, a.lo, mid - 1));
            }
            if (mid < a.hi) {
                p.right = new TreeNode(0);
                pending.push(new Part(p.right, mid + 1, a.hi));
            }
        }
        return root;
    }
}
