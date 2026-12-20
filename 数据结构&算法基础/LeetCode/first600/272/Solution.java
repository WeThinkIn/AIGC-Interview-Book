class Solution {
    public List<Integer> closestKValues(TreeNode root, double target, int k) {
        Deque<TreeNode> lo = new ArrayDeque<>(), hi = new ArrayDeque<>();
        while (root != null) {
            if (root.val <= target) {
                lo.push(root);
                root = root.right;
            } else {
                hi.push(root);
                root = root.left;
            }
        }
        List<Integer> out = new ArrayList<>();
        while (k-- > 0) {
            boolean low =
                hi.isEmpty() || (!lo.isEmpty() && target - lo.peek().val <= hi.peek().val - target);
            var st = low ? lo : hi;
            var p = st.pop();
            out.add(p.val);
            p = low ? p.left : p.right;
            while (p != null) {
                st.push(p);
                p = low ? p.right : p.left;
            }
        }
        return out;
    }
}
