class Solution {
    public boolean isStrobogrammatic(String num) {
        String rev = "01----9-86";
        for (int i = 0, j = num.length() - 1; i <= j; i++, j--)
            if (rev.charAt(num.charAt(i) - '0') != num.charAt(j)) return false;
        return true;
    }
}
