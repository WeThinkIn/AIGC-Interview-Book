class Solution {
    private List<Integer> solve(String s, int l, int r, List<Integer>[][] memo) {
        if (memo[l][r] != null) return memo[l][r];
        List<Integer> out = new ArrayList<>();
        for (int i = l; i <= r; i++) {
            char c = s.charAt(i);
            if (Character.isDigit(c)) continue;
            List<Integer> a = solve(s, l, i - 1, memo), b = solve(s, i + 1, r, memo);
            for (int x : a)
                for (int y : b)
                    out.add(c == '+' ? x + y : c == '-' ? x - y : x * y);
        }
        if (out.isEmpty()) out.add(Integer.parseInt(s.substring(l, r + 1)));
        return memo[l][r] = out;
    }
    public List<Integer> diffWaysToCompute(String expression) {
        int n = expression.length();
        List<Integer>[][] memo = new List[n][n];
        return solve(expression, 0, n - 1, memo);
    }
}
