class Solution {
    public int lengthOfLastWord(String s) {
        int i = s.length();
        while (i > 0 && s.charAt(i - 1) == ' ') i--;
        int end = i;
        while (i > 0 && s.charAt(i - 1) != ' ') i--;
        return end - i;
    }
}
