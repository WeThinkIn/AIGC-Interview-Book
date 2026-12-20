class Solution {
    public String validIPAddress(String queryIP) {
        boolean v4 = queryIP.indexOf('.') >= 0;
        char sep = v4 ? '.' : ':';
        int groups = 0, start = 0, n = queryIP.length(), value = 0;
        for (int i = 0; i <= n; i++) {
            if (i == n || queryIP.charAt(i) == sep) {
                int len = i - start;
                if (len == 0 || len > (v4 ? 3 : 4)) return "Neither";
                if (v4 && (value > 255 || (len > 1 && queryIP.charAt(start) == '0')))
                    return "Neither";
                groups++;
                start = i + 1;
                value = 0;
                continue;
            }
            if (i - start >= 4) return "Neither";
            char c = queryIP.charAt(i);
            if (c >= '0' && c <= '9')
                value = value * 10 + c - '0';
            else if (v4 || !((c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')))
                return "Neither";
        }
        if (groups != (v4 ? 4 : 8)) return "Neither";
        return v4 ? "IPv4" : "IPv6";
    }
}
