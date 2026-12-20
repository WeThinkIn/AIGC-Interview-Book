class Solution {
    public char findTheDifference(String s, String t) {
        char ans = t.charAt(s.length());
        for (int i = 0; i < s.length(); i++)
            ans ^= s.charAt(i) ^ t.charAt(i);
        return ans;
    }
}
