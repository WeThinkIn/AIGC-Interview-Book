class Solution {
    public String splitLoopedString(String[] strs) {
        StringBuilder seq = new StringBuilder();
        char high = 0;
        for (String s : strs) {
            String t = new StringBuilder(s).reverse().toString();
            seq.append(s.compareTo(t) > 0 ? s : t);
            for (int j = 0; j < s.length(); j++)
                if (s.charAt(j) > high) high = s.charAt(j);
        }
        String best = "";
        int offset = 0;
        for (String s : strs) {
            String mid = seq.substring(offset + s.length()) + seq.substring(0, offset);
            String rev = new StringBuilder(s).reverse().toString();
            for (String t : new String[] {s, rev})
                for (int i = 0; i < t.length(); i++)
                    if (t.charAt(i) == high) {
                        String x = t.substring(i) + mid + t.substring(0, i);
                        if (x.compareTo(best) > 0) best = x;
                    }
            offset += s.length();
        }
        return best;
    }
}
