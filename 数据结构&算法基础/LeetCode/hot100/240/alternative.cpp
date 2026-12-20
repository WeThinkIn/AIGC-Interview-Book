class Solution {
public:
    bool searchMatrix(vector<vector<int>>& matrix, int target) {
        int end = matrix[0].size();
        for (int i = 0; i < matrix.size() && end > 0; i++) {
            if (matrix[i][0] > target) break;
            if (matrix[i][end - 1] < target) continue;
            int l = 0, r = end - 1;
            while (l < r) {
                int mid = (l + r) / 2;
                if (matrix[i][mid] < target)
                    l = mid + 1;
                else
                    r = mid;
            }
            if (matrix[i][l] == target) return true;
            end = l;
        }
        return false;
    }
};
