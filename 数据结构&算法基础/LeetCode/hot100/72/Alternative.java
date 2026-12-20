class Solution {
    public int minDistance(String word1, String word2) {
        if (word1.length() < word2.length()) {
            String t = word1;
            word1 = word2;
            word2 = t;
        }
        int m = word1.length(), n = word2.length(), lo = 0;
        while (lo < n && word1.charAt(lo) == word2.charAt(lo))
            ++lo;
        while (n > lo && word1.charAt(m - 1) == word2.charAt(n - 1)) {
            --m;
            --n;
        }
        if (n == lo) return m - lo;
        int width = n - lo;
        int[] cost = new int[width + 1];
        for (int j = 1; j <= width; j++)
            cost[j] = j;
        for (int i = lo; i < m; i++) {
            int diag = cost[0]++;
            char c = word1.charAt(i);
            for (int j = 1; j <= width; j++) {
                int up = cost[j];
                if (c == word2.charAt(lo + j - 1))
                    cost[j] = diag;
                else
                    cost[j] = 1 + Math.min(diag, Math.min(up, cost[j - 1]));
                diag = up;
            }
        }
        return cost[width];
    }
}
