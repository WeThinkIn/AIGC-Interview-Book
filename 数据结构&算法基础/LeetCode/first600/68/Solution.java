class Solution {
    public List<String> fullJustify(String[] words, int maxWidth) {
        List<String> out = new ArrayList<>();
        for (int i = 0; i < words.length;) {
            int end = i, sum = 0;
            while (end < words.length && sum + end - i + words[end].length() <= maxWidth)
                sum += words[end++].length();
            int gaps = end - i - 1, spaces = maxWidth - sum;
            boolean last = end == words.length;
            StringBuilder line = new StringBuilder(maxWidth);
            line.append(words[i]);
            for (int j = 0; j < gaps; j++) {
                int n = last ? 1 : spaces / gaps + (j < spaces % gaps ? 1 : 0);
                line.append(" ".repeat(n)).append(words[i + j + 1]);
            }
            line.append(" ".repeat(maxWidth - line.length()));
            out.add(line.toString());
            i = end;
        }
        return out;
    }
}
