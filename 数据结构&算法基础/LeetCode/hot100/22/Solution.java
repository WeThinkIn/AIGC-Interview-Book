class Solution {
    private void build(char[] line, int left, int right, List<String> ans) {
        if (right * 2 == line.length) {
            ans.add(new String(line));
            return;
        }
        if (left * 2 < line.length) {
            line[left + right] = '(';
            build(line, left + 1, right, ans);
        }
        if (right < left) {
            line[left + right] = ')';
            build(line, left, right + 1, ans);
        }
    }
    public List<String> generateParenthesis(int n) {
        List<String> ans = new ArrayList<>();
        build(new char[n * 2], 0, 0, ans);
        return ans;
    }
}
