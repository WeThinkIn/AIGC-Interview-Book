class Solution {
    public boolean canPermutePalindrome(String s) {
        boolean[] odd = new boolean[256];
        int count = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            odd[c] = !odd[c];
            count += odd[c] ? 1 : -1;
        }
        return count <= 1;
    }
}
