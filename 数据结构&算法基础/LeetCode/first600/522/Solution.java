class Solution {
    public int findLUSlength(String[] strs) {
        int best = -1;
        for (int i = 0; i < strs.length; i++) {
            String s = strs[i];
            if (s.length() <= best) continue;
            boolean ok = true;
            for (int j = 0; j < strs.length; j++) {
                String t = strs[j];
                if (i == j || t.length() < s.length()) continue;
                int p = 0;
                for (int k = 0; k < t.length() && p < s.length(); k++)
                    if (t.charAt(k) == s.charAt(p)) p++;
                if (p == s.length()) {
                    ok = false;
                    break;
                }
            }
            if (ok) best = s.length();
        }
        return best;
    }
}
