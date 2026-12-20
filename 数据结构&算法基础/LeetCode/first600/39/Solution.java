class Solution {
    private void search(int[] a, int i, int left, List<Integer> path, List<List<Integer>> out) {
        if (left == 0) {
            out.add(new ArrayList<>(path));
            return;
        }
        for (int j = i; j < a.length && a[j] <= left; ++j) {
            path.add(a[j]);
            search(a, j, left - a[j], path, out);
            path.remove(path.size() - 1);
        }
    }
    public List<List<Integer>> combinationSum(int[] candidates, int target) {
        Arrays.sort(candidates);
        List<List<Integer>> ans = new ArrayList<>();
        search(candidates, 0, target, new ArrayList<>(), ans);
        return ans;
    }
}
