class Solution {
    public int longestCommonSubsequence(String text1, String text2) {
        if (text1.length() < text2.length()) {
            String temp = text1;
            text1 = text2;
            text2 = temp;
        }
        char[] pattern = text2.toCharArray();
        int[] row = new int[pattern.length + 1];
        for (int i = 0; i < text1.length(); ++i) {
            char c = text1.charAt(i);
            int diagonal = 0;
            for (int j = 1; j <= pattern.length; ++j) {
                int above = row[j];
                if (c == pattern[j - 1])
                    row[j] = diagonal + 1;
                else if (row[j - 1] > above)
                    row[j] = row[j - 1];
                diagonal = above;
            }
        }
        return row[pattern.length];
    }
}
