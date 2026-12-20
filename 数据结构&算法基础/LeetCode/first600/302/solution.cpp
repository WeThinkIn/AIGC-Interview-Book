class Solution {
public:
    int minArea(vector<vector<char>>& image, int x, int y) {
        int m = image.size(), n = image[0].size();
        auto edge = [&](int lo, int hi, int width, bool row, bool first) {
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                bool black = false;
                for (int j = 0; j < width; j++)
                    if ((row ? image[mid][j] : image[j][mid]) == '1') {
                        black = true;
                        break;
                    }
                if (black == first)
                    hi = mid;
                else
                    lo = mid + 1;
            }
            return lo;
        };
        return (edge(x + 1, m, n, true, false) - edge(0, x, n, true, true)) *
               (edge(y + 1, n, m, false, false) - edge(0, y, m, false, true));
    }
};
