class Solution {
    public boolean searchMatrix(int[][] matrix, int target) {
        int n = matrix[0].length, lo = 0, hi = matrix.length * n;
        while (lo < hi) {
            int mid = (lo + hi) / 2, x = matrix[mid / n][mid % n];
            if (x < target)
                lo = mid + 1;
            else if (x > target)
                hi = mid;
            else
                return true;
        }
        return false;
    }
}
