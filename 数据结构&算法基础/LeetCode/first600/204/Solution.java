class Solution {
    public int countPrimes(int n) {
        if (n < 3)
            return 0;
        boolean[] composite = new boolean[n / 2];
        int count = n / 2;
        for (int i = 3; i <= ((n - 1) / i); i += 2) {
            if (composite[i / 2])
                continue;
            for (int j = i * i; j < n; j += 2 * i)
                if (!composite[j / 2]) {
                    composite[j / 2] = true;
                    count--;
                }
        }
        return count;
    }
}
