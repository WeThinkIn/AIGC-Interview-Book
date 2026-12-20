class Solution {
    private static class Part {
        TreeNode node;
        int start, lo, hi;
        Part(TreeNode node, int start, int lo, int hi) {
            this.node = node;
            this.start = start;
            this.lo = lo;
            this.hi = hi;
        }
    }
    public TreeNode buildTree(int[] preorder, int[] inorder) {
        int n = preorder.length;
        if (n == 0) return null;
        Map<Integer, Integer> pos = new HashMap<>(n * 2);
        for (int i = 0; i < n; i++)
            pos.put(inorder[i], i);
        TreeNode root = new TreeNode(preorder[0]);
        Deque<Part> todo = new ArrayDeque<>();
        todo.push(new Part(root, 0, 0, n));
        while (!todo.isEmpty()) {
            Part part = todo.pop();
            TreeNode node = part.node;
            int mid = pos.get(node.val), lo = part.lo, hi = part.hi, start = part.start;
            if (mid + 1 < hi) {
                int j = start + mid - lo + 1;
                node.right = new TreeNode(preorder[j]);
                todo.push(new Part(node.right, j, mid + 1, hi));
            }
            if (lo < mid) {
                node.left = new TreeNode(preorder[start + 1]);
                todo.push(new Part(node.left, start + 1, lo, mid));
            }
        }
        return root;
    }
}
