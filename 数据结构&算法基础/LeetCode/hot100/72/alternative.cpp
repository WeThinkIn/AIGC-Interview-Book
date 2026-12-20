class Solution {
public:
    int minDistance(string word1, string word2) {
        if (word1.size() < word2.size()) swap(word1, word2);
        int m = word1.size(), n = word2.size(), lo = 0;
        while (lo < n && word1[lo] == word2[lo])
            ++lo;
        while (n > lo && word1[m - 1] == word2[n - 1]) {
            --m;
            --n;
        }
        if (n == lo) return m - lo;
        int width = n - lo;
        vector<int> cost(width + 1);
        iota(cost.begin(), cost.end(), 0);
        for (int i = lo; i < m; i++) {
            int last = cost[0]++;
            for (int j = 1; j <= width; j++) {
                int up = cost[j];
                if (word1[i] == word2[lo + j - 1])
                    cost[j] = last;
                else
                    cost[j] = 1 + min(last, min(up, cost[j - 1]));
                last = up;
            }
        }
        return cost[width];
    }
};
