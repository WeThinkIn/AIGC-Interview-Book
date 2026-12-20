class Solution {
    int nextValue(int n) {
        int sum = 0;
        while (n > 0) {
            int x = n % 10;
            n /= 10;
            sum += x * x;
        }
        return sum;
    }

public:
    bool isHappy(int n) {
        int slow = n, fast = n;
        do {
            slow = nextValue(slow);
            fast = nextValue(nextValue(fast));
        } while (slow != fast);
        return slow == 1;
    }
};
