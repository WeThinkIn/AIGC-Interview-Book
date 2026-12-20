class Solution {
    public boolean isOneEditDistance(String s, String t) {
        if (s.length() > t.length()) return isOneEditDistance(t, s);
        int m = s.length(), n = t.length();
        if (n - m > 1) return false;
        int i = 0;
        while (i < m && s.charAt(i) == t.charAt(i))
            i++;
        if (i == m) return n > m;
        if (m == n) i++;
        for (; i < m; i++)
            if (s.charAt(i) != t.charAt(i + n - m)) return false;
        return true;
    }
}
