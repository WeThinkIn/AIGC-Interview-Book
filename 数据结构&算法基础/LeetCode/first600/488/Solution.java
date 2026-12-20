class Solution {
    private String shrink(String s) {
        for (int i = 0; i < s.length();) {
            int j = i + 1;
            while (j < s.length() && s.charAt(j) == s.charAt(i))
                j++;
            if (j - i >= 3) {
                s = s.substring(0, i) + s.substring(j);
                i = 0;
            } else
                i = j;
        }
        return s;
    }
    private int solve(String s, String h, Map<String, Integer> memo) {
        if (s.isEmpty()) return 0;
        if (h.isEmpty()) return 6;
        String key = s + "|" + h;
        Integer known = memo.get(key);
        if (known != null) return known;
        int best = 6;
        for (int j = 0; j < h.length(); j++) {
            char c = h.charAt(j);
            if (j > 0 && c == h.charAt(j - 1)) continue;
            String rest = h.substring(0, j) + h.substring(j + 1);
            for (int i = 0; i < s.length(); i++) {
                if (i > 0 && s.charAt(i - 1) == c) continue;
                if (s.charAt(i) != c && (i == 0 || s.charAt(i - 1) != s.charAt(i))) continue;
                String t = s.substring(0, i) + c + s.substring(i);
                best = Math.min(best, 1 + solve(shrink(t), rest, memo));
            }
        }
        memo.put(key, best);
        return best;
    }
    public int findMinStep(String board, String hand) {
        char[] a = hand.toCharArray();
        Arrays.sort(a);
        int ans = solve(board, new String(a), new HashMap<>());
        return ans <= hand.length() ? ans : -1;
    }
}
