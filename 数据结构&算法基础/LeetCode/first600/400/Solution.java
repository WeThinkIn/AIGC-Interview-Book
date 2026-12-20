class Solution {
    public int findNthDigit(int n) {
        long start = 1, index = (long) n - 1;
        int digits = 1;
        while (index >= 9 * start * digits) {
            index -= 9 * start * digits;
            start *= 10;
            digits++;
        }
        long x = start + index / digits;
        for (int i = (int) (index % digits) + 1; i < digits; i++)
            x /= 10;
        return (int) (x % 10);
    }
}
