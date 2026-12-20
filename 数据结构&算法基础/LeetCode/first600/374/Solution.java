class Solution extends GuessGame {
    public int guessNumber(int n) {
        int l = 1, r = n;
        while (l < r) {
            int mid = l + (r - l) / 2, cmp = guess(mid);
            if (cmp == 0) return mid;
            if (cmp < 0)
                r = mid - 1;
            else
                l = mid + 1;
        }
        return l;
    }
}
