class Solution {
    private int countUp(String s, boolean include) {
        int n = s.length(), ans = 0, ways = 4;
        for (int i = 1; i < n; i++) {
            if (i == 1)
                ans += 3;
            else {
                ans += ways * (i % 2 == 1 ? 3 : 1);
                if (i % 2 == 1) ways *= 5;
            }
        }
        int h = (n + 1) / 2;
        String[] options = new String[h];
        Arrays.fill(options, "01689");
        options[0] = "1689";
        if (n % 2 == 1) options[h - 1] = "018";
        int tail = 1;
        for (String v : options)
            tail *= v.length();
        for (int i = 0; i < h; i++) {
            String v = options[i];
            tail /= v.length();
            for (int j = 0; j < v.length(); j++)
                if (v.charAt(j) < s.charAt(i)) ans += tail;
            if (v.indexOf(s.charAt(i)) < 0) return ans;
        }
        StringBuilder x = new StringBuilder(s.substring(0, h));
        for (int i = n / 2 - 1; i >= 0; i--)
            x.append("01----9-86".charAt(s.charAt(i) - '0'));
        int cmp = x.toString().compareTo(s);
        return ans + (cmp < 0 || (include && cmp == 0) ? 1 : 0);
    }
    public int strobogrammaticInRange(String low, String high) {
        return countUp(high, true) - countUp(low, false);
    }
}
