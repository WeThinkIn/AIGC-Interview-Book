class Vector2D {
    const vector<vector<int>>& rows;
    int i = 0, j = 0;

public:
    Vector2D(vector<vector<int>>& vec) : rows(vec) {}
    bool hasNext() {
        while (i < rows.size() && j == rows[i].size()) {
            i++;
            j = 0;
        }
        return i < rows.size();
    }
    int next() {
        hasNext();
        return rows[i][j++];
    }
};
