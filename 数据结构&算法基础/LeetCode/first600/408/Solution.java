class Solution {
    public boolean validWordAbbreviation(String word, String abbr) {
        int n = word.length(), m = abbr.length(), p = 0;
        for (int i = 0; i < m;) {
            char c = abbr.charAt(i);
            if (c >= '0' && c <= '9') {
                if (c == '0') return false;
                int count = 0;
                while (i < m && abbr.charAt(i) >= '0' && abbr.charAt(i) <= '9') {
                    count = count * 10 + abbr.charAt(i++) - '0';
                    if (count > n - p) return false;
                }
                p += count;
            } else {
                if (p == n || word.charAt(p++) != c) return false;
                i++;
            }
        }
        return p == n;
    }
}
