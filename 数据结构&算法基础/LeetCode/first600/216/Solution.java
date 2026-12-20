class Solution {
    private void dfs(int start, int left, int sum, List<Integer> path, List<List<Integer>> out) {
        if (left == 0) {
            if (sum == 0) out.add(new ArrayList<>(path));
            return;
        }
        if (left * (2 * start + left - 1) > 2 * sum || left * (19 - left) < 2 * sum) return;
        for (int x = start; x <= 10 - left && x <= sum; x++) {
            path.add(x);
            dfs(x + 1, left - 1, sum - x, path, out);
            path.remove(path.size() - 1);
        }
    }
    public List<List<Integer>> combinationSum3(int k, int n) {
        List<List<Integer>> out = new ArrayList<>();
        dfs(1, k, n, new ArrayList<>(), out);
        return out;
    }
}
