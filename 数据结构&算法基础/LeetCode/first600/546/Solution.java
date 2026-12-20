class Solution {
    private int solve(int[] a, int l, int r, int k, int n, int[] memo) {
        if (l > r) return 0;
        while (l < r && a[r] == a[r - 1]) {
            r--;
            k++;
        }
        int id = (l * n + r) * n + k;
        if (memo[id] != 0) return memo[id];
        int best = solve(a, l, r - 1, 0, n, memo) + (k + 1) * (k + 1);
        for (int i = l; i < r; i++)
            if (a[i] == a[r] && a[i + 1] != a[i])
                best = Math.max(
                    best, solve(a, l, i, k + 1, n, memo) + solve(a, i + 1, r - 1, 0, n, memo));
        return memo[id] = best;
    }
    public int removeBoxes(int[] boxes) {
        int n = boxes.length;
        return solve(boxes, 0, n - 1, 0, n, new int[n * n * n]);
    }
}
