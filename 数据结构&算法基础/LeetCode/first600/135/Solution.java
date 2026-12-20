class Solution {
    public int candy(int[] ratings) {
        int total = 1, up = 0, down = 0, peak = 0;
        for (int i = 1; i < ratings.length; i++) {
            if (ratings[i] >= ratings[i - 1]) {
                up = ratings[i] == ratings[i - 1] ? 0 : up + 1;
                peak = up;
                down = 0;
                total += up + 1;
            } else {
                up = 0;
                down++;
                total += down;
                if (down > peak)
                    total++;
            }
        }
        return total;
    }
}
