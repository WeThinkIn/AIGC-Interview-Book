class Solution {
    private void dfs(int i, int[] count, char[] buf, List<String> out) {
        if (i == buf.length / 2) {
            out.add(new String(buf));
            return;
        }
        for (int c = 0; c < 128; c++)
            if (count[c] >= 2) {
                count[c] -= 2;
                buf[i] = buf[buf.length - 1 - i] = (char) c;
                dfs(i + 1, count, buf, out);
                count[c] += 2;
            }
    }
    public List<String> generatePalindromes(String s) {
        int[] count = new int[128];
        for (int i = 0; i < s.length(); i++)
            count[s.charAt(i)]++;
        char[] out = new char[s.length()];
        int odds = 0;
        List<String> all = new ArrayList<>();
        for (int i = 0; i < 128; i++)
            if (count[i] % 2 == 1) {
                if (++odds > 1) return all;
                out[s.length() / 2] = (char) i;
            }
        dfs(0, count, out, all);
        return all;
    }
}
