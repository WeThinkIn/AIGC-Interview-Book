class Solution {
    public TreeNode lowestCommonAncestor(TreeNode root, TreeNode p, TreeNode q) {
        Map<TreeNode, TreeNode> parent = new IdentityHashMap<>();
        parent.put(root, null);
        Deque<TreeNode> todo = new ArrayDeque<>();
        todo.push(root);
        while (!parent.containsKey(p) || !parent.containsKey(q)) {
            TreeNode x = todo.pop();
            if (x.left != null) {
                parent.put(x.left, x);
                todo.push(x.left);
            }
            if (x.right != null) {
                parent.put(x.right, x);
                todo.push(x.right);
            }
        }
        Set<TreeNode> path = Collections.newSetFromMap(new IdentityHashMap<>());
        for (TreeNode x = p; x != null; x = parent.get(x)) path.add(x);
        while (!path.contains(q)) q = parent.get(q);
        return q;
    }
}
