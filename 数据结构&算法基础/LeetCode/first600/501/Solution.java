class Solution {
    public int[] findMode(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        int prev = 0, run = 0, best = 0;
        while (root != null) {
            if (root.left != null) {
                TreeNode p = root.left;
                while (p.right != null && p.right != root)
                    p = p.right;
                if (p.right == null) {
                    p.right = root;
                    root = root.left;
                    continue;
                }
                p.right = null;
            }
            run = root.val == prev ? run + 1 : 1;
            prev = root.val;
            if (run > best) {
                best = run;
                out.clear();
            }
            if (run == best) out.add(prev);
            root = root.right;
        }
        int[] result = new int[out.size()];
        for (int i = 0; i < result.length; i++)
            result[i] = out.get(i);
        return result;
    }
}
