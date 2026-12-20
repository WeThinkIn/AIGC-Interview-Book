class Solution {
    private void dfs(List<NestedInteger> a, int depth, int[] info) {
        for (var t : a)
            if (t.isInteger()) {
                int x = t.getInteger();
                info[0] += depth * x;
                info[1] += x;
                info[2] = Math.max(info[2], depth);
            } else
                dfs(t.getList(), depth + 1, info);
    }
    public int depthSumInverse(List<NestedInteger> nestedList) {
        int[] info = new int[3];
        dfs(nestedList, 1, info);
        return (info[2] + 1) * info[1] - info[0];
    }
}
