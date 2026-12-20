class Solution {
    private void dfs(
        int[] a, int first, int goal, List<Integer> path, List<List<Integer>> out) {
        if (goal == 0) {
            out.add(new ArrayList<>(path));
            return;
        }
        for (int i = first; i < a.length && a[i] <= goal; i++) {
            if (i > first && a[i] == a[i - 1])
                continue;
            path.add(a[i]);
            dfs(a, i + 1, goal - a[i], path, out);
            path.remove(path.size() - 1);
        }
    }
    public List<List<Integer>> combinationSum2(int[] candidates, int target) {
        Arrays.sort(candidates);
        List<List<Integer>> out = new ArrayList<>();
        dfs(candidates, 0, target, new ArrayList<>(), out);
        return out;
    }
}
