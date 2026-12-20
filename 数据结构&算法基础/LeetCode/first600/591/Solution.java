class Solution {
    public boolean isValid(String code) {
        Deque<String> st = new ArrayDeque<>();
        int i = 0, n = code.length();
        if (n == 0) return false;
        while (i < n) {
            if (i > 0 && st.isEmpty()) return false;
            if (code.charAt(i) != '<') {
                if (st.isEmpty()) return false;
                i++;
                continue;
            }
            if (code.startsWith("<![CDATA[", i)) {
                if (st.isEmpty()) return false;
                int end = code.indexOf("]]>", i + 9);
                if (end < 0) return false;
                i = end + 3;
                continue;
            }
            i++;
            boolean close = i < n && code.charAt(i) == '/';
            if (close) i++;
            int start = i;
            while (i < n && code.charAt(i) >= 'A' && code.charAt(i) <= 'Z')
                ++i;
            if (i == n || code.charAt(i) != '>' || i == start || i - start > 9) return false;
            String tag = code.substring(start, i);
            if (close) {
                if (st.isEmpty() || !st.pop().equals(tag)) return false;
            } else
                st.push(tag);
            i++;
        }
        return st.isEmpty();
    }
}
