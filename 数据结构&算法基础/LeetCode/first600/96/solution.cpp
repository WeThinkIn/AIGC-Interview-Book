class Solution {
public:
    int numTrees(int n) {
        long long count = 1;
        for (int k = 1; k <= n; k++) count = count * (4 * k - 2) / (k + 1);
        return (int)count;
    }
};
