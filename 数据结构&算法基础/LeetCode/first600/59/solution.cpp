class Solution {
public:
    vector<vector<int>> generateMatrix(int n) {
        vector<vector<int>> a(n, vector<int>(n));
        int value = 1;
        for (int lo = 0, hi = n - 1; lo <= hi; lo++, hi--) {
            for (int j = lo; j <= hi; j++) a[lo][j] = value++;
            for (int i = lo + 1; i <= hi; i++) a[i][hi] = value++;
            if (lo == hi) break;
            for (int j = hi - 1; j >= lo; j--) a[hi][j] = value++;
            for (int i = hi - 1; i > lo; i--) a[i][lo] = value++;
        }
        return a;
    }
};
