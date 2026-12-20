class Solution {
    public String reverseWords(String s) {
        StringBuilder out = new StringBuilder(s.length());
        int end = s.length();
        while (end > 0) {
            while (end > 0 && s.charAt(end - 1) == ' ') end--;
            if (end == 0)
                break;
            int begin = end - 1;
            while (begin > 0 && s.charAt(begin - 1) != ' ') begin--;
            if (out.length() != 0)
                out.append(' ');
            out.append(s, begin, end);
            end = begin;
        }
        return out.toString();
    }
}
