class Solution {
public:
    int countNumbersWithUniqueDigits(int n) {
        int ans = 1, ways = 9;
        for (int i = 1; i <= n && i <= 10; i++) {
            ans += ways;
            ways *= 10 - i;
        }
        return ans;
    }
};
