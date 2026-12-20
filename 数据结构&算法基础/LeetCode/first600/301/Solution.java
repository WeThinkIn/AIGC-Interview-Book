class Solution {
    private void dfs(String s, int start, int cut, char open, char close, List<String> out) {
        int balance = 0;
        for (int i = start; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == open) balance++;
            if (c == close) balance--;
            if (balance >= 0) continue;
            for (int j = cut; j <= i; j++)
                if (s.charAt(j) == close && (j == cut || s.charAt(j - 1) != close))
                    dfs(s.substring(0, j) + s.substring(j + 1), i, j, open, close, out);
            return;
        }
        String t = new StringBuilder(s).reverse().toString();
        if (open == '(')
            dfs(t, 0, 0, ')', '(', out);
        else
            out.add(t);
    }
    public List<String> removeInvalidParentheses(String s) {
        List<String> out = new ArrayList<>();
        dfs(s, 0, 0, '(', ')', out);
        return out;
    }
}
