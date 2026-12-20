class Solution {
    public int wordsTyping(String[] sentence, int rows, int cols) {
        String s = String.join(" ", sentence) + " ";
        int len = s.length();
        int[] offset = new int[len];
        for (int i = 0; i < len; i++)
            if (s.charAt(i) == ' ')
                offset[i] = 1;
            else if (i > 0)
                offset[i] = offset[i - 1] - 1;
        long p = 0;
        while (rows-- > 0) {
            p += cols;
            p += offset[(int) (p % len)];
        }
        return (int) (p / len);
    }
}
