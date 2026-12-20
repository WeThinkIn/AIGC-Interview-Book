class Solution {
    private void visit(int start, int depth, String[][] words, int[] ends, String[] path,
        List<List<String>> answers) {
        if (start == path.length) {
            answers.add(Arrays.asList(Arrays.copyOf(path, depth)));
            return;
        }
        for (int bits = ends[start]; bits != 0; bits &= bits - 1) {
            int j = Integer.numberOfTrailingZeros(bits);
            path[depth] = words[start][j];
            visit(j + 1, depth + 1, words, ends, path, answers);
        }
    }
    public List<List<String>> partition(String s) {
        int n = s.length();
        String[][] words = new String[n][n];
        int[] ends = new int[n];
        for (int i = n - 1; i >= 0; --i) {
            for (int j = i; j < n; ++j) {
                if (s.charAt(i) == s.charAt(j) && (j - i < 2 || words[i + 1][j - 1] != null)) {
                    ends[i] |= 1 << j;
                    words[i][j] = s.substring(i, j + 1);
                }
            }
        }
        List<List<String>> result = new ArrayList<>();
        visit(0, 0, words, ends, new String[n], result);
        return result;
    }
}
