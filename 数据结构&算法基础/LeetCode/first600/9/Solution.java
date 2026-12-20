class Solution {
    public boolean isPalindrome(int x) {
        if (x < 0 || (x != 0 && x % 10 == 0))
            return false;
        int tail = 0;
        while (x > tail) {
            tail = 10 * tail + x % 10;
            x /= 10;
        }
        return x == tail || x == tail / 10;
    }
}
