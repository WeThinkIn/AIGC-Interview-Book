class Solution {
    public String decodeString(String s) {
        StringBuilder out = new StringBuilder();
        int[] starts = new int[s.length()], repeats = new int[s.length()];
        int top = 0, k = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c >= '0' && c <= '9')
                k = k * 10 + c - '0';
            else if (c == '[') {
                starts[top] = out.length();
                repeats[top++] = k;
                k = 0;
            } else if (c == ']') {
                int start = starts[--top], end = out.length();
                for (int t = 1; t < repeats[top]; t++)
                    out.append(out, start, end);
            } else
                out.append(c);
        }
        return out.toString();
    }
}
