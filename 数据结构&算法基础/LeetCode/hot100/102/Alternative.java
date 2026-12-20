class Solution {
    public List<List<Integer>> levelOrder(TreeNode root) {
        List<List<Integer>> result = new ArrayList<>();
        Deque<TreeNode> todo = new ArrayDeque<>();
        Deque<Integer> levels = new ArrayDeque<>();
        if (root != null) {
            todo.push(root);
            levels.push(0);
        }
        while (!todo.isEmpty()) {
            TreeNode node = todo.pop();
            int d = levels.pop();
            if (d == result.size()) result.add(new ArrayList<>());
            result.get(d).add(node.val);
            if (node.right != null) {
                todo.push(node.right);
                levels.push(d + 1);
            }
            if (node.left != null) {
                todo.push(node.left);
                levels.push(d + 1);
            }
        }
        return result;
    }
}
