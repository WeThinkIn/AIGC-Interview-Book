class Solution {
    public int minCostII(int[][] costs) {
        int a = 0, b = 0, index = -1;
        for (int[] row : costs) {
            int x = Integer.MAX_VALUE, y = Integer.MAX_VALUE, p = -1;
            for (int j = 0; j < row.length; j++) {
                int price = row[j] + (j == index ? b : a);
                if (price < x) {
                    y = x;
                    x = price;
                    p = j;
                } else if (price < y)
                    y = price;
            }
            a = x;
            b = y;
            index = p;
        }
        return a;
    }
}
