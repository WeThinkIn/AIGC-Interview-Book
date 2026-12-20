class Solution {
    public String countAndSay(int n) {
        String s = "1";
        while (--n > 0) {
            StringBuilder next = new StringBuilder();
            for (int i = 0, j; i < s.length(); i = j) {
                j = i + 1;
                while (j < s.length() && s.charAt(j) == s.charAt(i)) j++;
                next.append(j - i).append(s.charAt(i));
            }
            s = next.toString();
        }
        return s;
    }
}
