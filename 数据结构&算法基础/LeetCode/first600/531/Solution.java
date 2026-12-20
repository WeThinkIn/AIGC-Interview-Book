class Solution {
    public int findLonelyPixel(char[][] picture) {
        int m = picture.length, n = picture[0].length, ans = 0;
        int[] count = new int[n], only = new int[n];
        Arrays.fill(only, -1);
        for (int i = 0; i < m; i++) {
            int row = 0, k = -1;
            for (int j = 0; j < n; j++)
                if (picture[i][j] == 'B') {
                    row++;
                    count[j]++;
                    k = j;
                }
            if (row == 1) only[k] = i;
        }
        for (int j = 0; j < n; j++)
            if (count[j] == 1 && only[j] >= 0) ans++;
        return ans;
    }
}
