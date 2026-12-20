class Solution {
    public int lastRemaining(int n) {
        int first = 1, step = 1;
        boolean forward = true;
        while (n > 1) {
            if (forward || n % 2 == 1) first += step;
            forward = !forward;
            step *= 2;
            n /= 2;
        }
        return first;
    }
}
