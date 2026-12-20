class Solution {
    private void visit(int[] a, int i, List<List<Integer>> out) {
        if (i == a.length) {
            List<Integer> row = new ArrayList<>(a.length);
            for (int x : a) row.add(x);
            out.add(row);
            return;
        }
        for (int j = i; j < a.length; j++) {
            int t = a[i];
            a[i] = a[j];
            a[j] = t;
            visit(a, i + 1, out);
            a[j] = a[i];
            a[i] = t;
        }
    }
    public List<List<Integer>> permute(int[] nums) {
        List<List<Integer>> out = new ArrayList<>();
        visit(nums, 0, out);
        return out;
    }
}
