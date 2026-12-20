class Solution {
    public int findBlackPixel(char[][] picture, int target) {
        int n = picture[0].length, ans = 0;
        int[] col = new int[n];
        Map<String, Integer> freq = new HashMap<>();
        for (char[] row : picture) {
            int count = 0;
            for (int j = 0; j < n; j++)
                if (row[j] == 'B') {
                    count++;
                    col[j]++;
                }
            if (count == target) freq.merge(new String(row), 1, Integer::sum);
        }
        for (var e : freq.entrySet())
            if (e.getValue() == target)
                for (int j = 0; j < n; j++)
                    if (col[j] == target && e.getKey().charAt(j) == 'B') ans += target;
        return ans;
    }
}
