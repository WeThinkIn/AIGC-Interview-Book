class Solution {
    public int lengthLongestPath(String input) {
        int n = input.length(), best = 0;
        int[] prefix = new int[n + 2];
        for (int i = 0; i < n;) {
            int depth = 0;
            while (i < n && input.charAt(i) == '\t') {
                depth++;
                i++;
            }
            int start = i;
            boolean file = false;
            while (i < n && input.charAt(i) != '\n') {
                if (input.charAt(i) == '.') file = true;
                i++;
            }
            int len = prefix[depth] + i - start;
            if (file)
                best = Math.max(best, len);
            else
                prefix[depth + 1] = len + 1;
            i++;
        }
        return best;
    }
}
