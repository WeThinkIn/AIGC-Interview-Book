class Solution {
    private static class Node {
        Node[] next = new Node[26];
        int remaining;
        String word;
    }
    private int dfs(char[][] a, int i, int j, Node p, List<String> ans) {
        if (i < 0 || i >= a.length || j < 0 || j >= a[0].length || a[i][j] == '#') return 0;
        char c = a[i][j];
        Node t = p.next[c - 'a'];
        if (t == null || t.remaining == 0) return 0;
        int before = ans.size();
        if (t.word != null) {
            ans.add(t.word);
            t.word = null;
        }
        a[i][j] = '#';
        dfs(a, i - 1, j, t, ans);
        dfs(a, i + 1, j, t, ans);
        dfs(a, i, j - 1, t, ans);
        dfs(a, i, j + 1, t, ans);
        a[i][j] = c;
        int found = ans.size() - before;
        t.remaining -= found;
        return found;
    }
    public List<String> findWords(char[][] board, String[] words) {
        Node root = new Node();
        for (String word : words) {
            Node p = root;
            for (int i = 0; i < word.length(); i++) {
                int k = word.charAt(i) - 'a';
                if (p.next[k] == null) p.next[k] = new Node();
                p = p.next[k];
                p.remaining++;
            }
            p.word = word;
        }
        List<String> ans = new ArrayList<>();
        for (int i = 0; i < board.length; i++)
            for (int j = 0; j < board[0].length; j++)
                dfs(board, i, j, root, ans);
        return ans;
    }
}
