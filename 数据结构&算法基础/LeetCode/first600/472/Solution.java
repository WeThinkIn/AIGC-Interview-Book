class Solution {
    private static class Node {
        Node[] next = new Node[26];
        boolean end;
    }
    public List<String> findAllConcatenatedWordsInADict(String[] words) {
        Node root = new Node();
        for (String word : words) {
            Node p = root;
            for (int i = 0; i < word.length(); i++) {
                int c = word.charAt(i) - 'a';
                if (p.next[c] == null) p.next[c] = new Node();
                p = p.next[c];
            }
            p.end = true;
        }
        List<String> out = new ArrayList<>();
        for (String w : words) {
            int n = w.length();
            boolean[] ok = new boolean[n + 1];
            ok[0] = true;
            for (int i = 0; i < n && !ok[n]; i++)
                if (ok[i]) {
                    Node p = root;
                    for (int j = i; j < n; j++) {
                        p = p.next[w.charAt(j) - 'a'];
                        if (p == null) break;
                        if (p.end && (i > 0 || j + 1 < n)) ok[j + 1] = true;
                    }
                }
            if (n > 0 && ok[n]) out.add(w);
        }
        return out;
    }
}
