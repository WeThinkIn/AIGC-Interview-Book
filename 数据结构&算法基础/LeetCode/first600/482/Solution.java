class Solution {
    public String licenseKeyFormatting(String s, int k) {
        StringBuilder out = new StringBuilder();
        int run = 0;
        for (int i = s.length() - 1; i >= 0; i--) {
            if (s.charAt(i) == '-') continue;
            if (run == k) {
                out.append('-');
                run = 0;
            }
            out.append(Character.toUpperCase(s.charAt(i)));
            run++;
        }
        return out.reverse().toString();
    }
}
