class Solution {
    public int strongPasswordChecker(String password) {
        int n = password.length(), missing = 3, rep = 0, ones = 0, twos = 0;
        boolean upper = false, lower = false, digit = false;
        for (int i = 0; i < n;) {
            char c = password.charAt(i);
            if (c >= 'A' && c <= 'Z') upper = true;
            if (c >= 'a' && c <= 'z') lower = true;
            if (c >= '0' && c <= '9') digit = true;
            int start = i++;
            while (i < n && password.charAt(i) == c)
                i++;
            int len = i - start;
            if (len >= 3) {
                rep += len / 3;
                if (len % 3 == 0) ones++;
                if (len % 3 == 1) twos++;
            }
        }
        if (upper) missing--;
        if (lower) missing--;
        if (digit) missing--;
        if (n < 6) return Math.max(missing, 6 - n);
        if (n <= 20) return Math.max(missing, rep);
        int drop = n - 20, left = drop;
        int use = Math.min(ones, left);
        rep -= use;
        left -= use;
        use = Math.min(twos, left / 2);
        rep -= use;
        left -= use * 2;
        rep = Math.max(0, rep - left / 3);
        return drop + Math.max(rep, missing);
    }
}
