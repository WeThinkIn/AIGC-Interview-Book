class Solution {
    private TreeNode build(ListNode[] p, int size) {
        if (size == 0)
            return null;
        TreeNode left = build(p, size / 2);
        TreeNode root = new TreeNode(p[0].val);
        p[0] = p[0].next;
        root.left = left;
        root.right = build(p, size - 1 - size / 2);
        return root;
    }
    public TreeNode sortedListToBST(ListNode head) {
        int n = 0;
        for (ListNode p = head; p != null; p = p.next) n++;
        return build(new ListNode[] {head}, n);
    }
}
