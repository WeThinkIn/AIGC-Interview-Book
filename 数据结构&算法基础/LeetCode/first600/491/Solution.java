class Solution {
    private void dfs(int[] a, int start, List<Integer> path, List<List<Integer>> ans) {
        if (path.size() >= 2) ans.add(new ArrayList<>(path));
        boolean[] seen = new boolean[201];
        for (int i = start; i < a.length; i++) {
            int x = a[i];
            if ((!path.isEmpty() && x < path.get(path.size() - 1)) || seen[x + 100]) continue;
            seen[x + 100] = true;
            path.add(x);
            dfs(a, i + 1, path, ans);
            path.remove(path.size() - 1);
        }
    }
    public List<List<Integer>> findSubsequences(int[] nums) {
        List<List<Integer>> ans = new ArrayList<>();
        dfs(nums, 0, new ArrayList<>(), ans);
        return ans;
    }
}
