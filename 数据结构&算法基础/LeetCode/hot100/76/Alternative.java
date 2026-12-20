class Solution {
    public String minWindow(String s, String t) {
        int[] required = new int[128], freq = new int[128], indices = new int[s.length()];
        int want = 0, have = 0, size = 0;
        for (int i = 0; i < t.length(); i++)
            if (required[t.charAt(i)]++ == 0) want++;
        if (want == 0) return "";
        int best = s.length() + 1, pos = -1, head = 0;
        for (int r = 0; r < s.length(); r++) {
            char c = s.charAt(r);
            if (required[c] == 0) continue;
            indices[size++] = r;
            if (++freq[c] == required[c]) have++;
            while (have == want) {
                int l = indices[head++];
                if (r - l + 1 < best) {
                    best = r - l + 1;
                    pos = l;
                }
                char old = s.charAt(l);
                if (freq[old]-- == required[old]) have--;
            }
        }
        return pos < 0 ? "" : s.substring(pos, pos + best);
    }
}
