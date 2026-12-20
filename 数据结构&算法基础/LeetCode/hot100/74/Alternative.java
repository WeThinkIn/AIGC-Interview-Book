class Solution {
    public boolean searchMatrix(int[][] matrix, int target) {
        int lo = 0, hi = matrix.length, n = matrix[0].length;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (matrix[mid][n - 1] < target)
                lo = mid + 1;
            else
                hi = mid;
        }
        if (lo == matrix.length) return false;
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
}
