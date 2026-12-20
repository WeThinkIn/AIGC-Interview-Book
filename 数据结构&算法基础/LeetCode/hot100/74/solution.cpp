class Solution {
public:
    bool searchMatrix(vector<vector<int>>& matrix, int target) {
        int n = matrix[0].size(), lo = 0, hi = matrix.size() * n;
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
};
