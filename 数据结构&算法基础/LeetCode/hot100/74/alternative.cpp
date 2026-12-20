class Solution {
public:
    bool searchMatrix(vector<vector<int>>& matrix, int target) {
        int lo = 0, hi = matrix.size(), n = matrix[0].size();
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (matrix[mid][n - 1] < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        if (lo == matrix.size()) return false;
        int row = lo;
        lo = 0;
        hi = n - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (matrix[row][mid] < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        return matrix[row][lo] == target;
    }
};
