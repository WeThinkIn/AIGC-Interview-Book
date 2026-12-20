class Solution {
    public List<String> generateParenthesis(int n) {
        List<List<String>> dp = new ArrayList<>();
        dp.add(Collections.singletonList(""));
        for (int size = 1; size <= n; size++) {
            List<String> row = new ArrayList<>();
            for (int left = 0; left < size; left++) {
                for (String a : dp.get(left)) {
                    String prefix = "(" + a + ")";
                    for (String b : dp.get(size - 1 - left))
                        row.add(prefix + b);
                }
            }
            dp.add(row);
        }
        return dp.get(n);
    }
}
