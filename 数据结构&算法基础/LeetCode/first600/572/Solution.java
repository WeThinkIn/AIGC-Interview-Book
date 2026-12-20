class Solution {
    public boolean isSubtree(TreeNode root, TreeNode subRoot) {
        if (subRoot == null) return true;
        List<Integer> pat = new ArrayList<>();
        List<TreeNode> st = new ArrayList<>();
        st.add(subRoot);
        while (!st.isEmpty()) {
            TreeNode p = st.remove(st.size() - 1);
            pat.add(p == null ? Integer.MIN_VALUE : p.val);
            if (p != null) {
                st.add(p.right);
                st.add(p.left);
            }
        }
        int[] pi = new int[pat.size()];
        for (int i = 1, j = 0; i < pat.size(); i++) {
            int v = pat.get(i);
            while (j > 0 && v != pat.get(j))
                j = pi[j - 1];
            if (v == pat.get(j)) j++;
            pi[i] = j;
        }
        st.add(root);
        int j = 0;
        while (!st.isEmpty()) {
            TreeNode p = st.remove(st.size() - 1);
            int v = p == null ? Integer.MIN_VALUE : p.val;
            while (j > 0 && v != pat.get(j))
                j = pi[j - 1];
            if (v == pat.get(j) && ++j == pat.size()) return true;
            if (p != null) {
                st.add(p.right);
                st.add(p.left);
            }
        }
        return false;
    }
}
