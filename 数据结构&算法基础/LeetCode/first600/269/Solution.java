class Solution {
    public String alienOrder(String[] words) {
        boolean[] seen = new boolean[26];
        boolean[][] g = new boolean[26][26];
        int[] in = new int[26];
        int count = 0;
        for (String w : words)
            for (int i = 0; i < w.length(); i++)
                seen[w.charAt(i) - 'a'] = true;
        for (int i = 1; i < words.length; i++) {
            String a = words[i - 1], b = words[i];
            int j = 0;
            while (j < a.length() && j < b.length() && a.charAt(j) == b.charAt(j))
                j++;
            if (j == b.length() && a.length() > b.length()) return "";
            if (j == a.length() || j == b.length()) continue;
            int x = a.charAt(j) - 'a', y = b.charAt(j) - 'a';
            if (!g[x][y]) {
                g[x][y] = true;
                in[y]++;
            }
        }
        StringBuilder q = new StringBuilder();
        for (int i = 0; i < 26; i++)
            if (seen[i]) {
                count++;
                if (in[i] == 0) q.append((char) ('a' + i));
            }
        for (int h = 0; h < q.length(); h++)
            for (int i = 0; i < 26; i++)
                if (g[q.charAt(h) - 'a'][i] && --in[i] == 0) q.append((char) ('a' + i));
        return q.length() == count ? q.toString() : "";
    }
}
