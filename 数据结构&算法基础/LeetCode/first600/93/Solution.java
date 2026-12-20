class Solution {
    private void visit(String s, int i, int left, StringBuilder cur, List<String> out) {
        if (s.length() - i < left || s.length() - i > 3 * left)
            return;
        if (left == 0) {
            out.add(cur.toString());
            return;
        }
        int val = 0, k = cur.length();
        if (k != 0)
            cur.append('.');
        for (int j = i; j < s.length() && j < i + 3; j++) {
            val = val * 10 + s.charAt(j) - '0';
            if (val > 255)
                break;
            cur.append(s.charAt(j));
            visit(s, j + 1, left - 1, cur, out);
            if (val == 0)
                break;
        }
        cur.setLength(k);
    }
    public List<String> restoreIpAddresses(String s) {
        List<String> out = new ArrayList<>();
        visit(s, 0, 4, new StringBuilder(), out);
        return out;
    }
}
