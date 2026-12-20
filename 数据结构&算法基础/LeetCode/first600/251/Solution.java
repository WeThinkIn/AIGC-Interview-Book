class Vector2D {
    private final int[][] rows;
    private int i, j;
    public Vector2D(int[][] vec) {
        rows = vec;
    }
    public boolean hasNext() {
        while (i < rows.length && j == rows[i].length) {
            i++;
            j = 0;
        }
        return i < rows.length;
    }
    public int next() {
        hasNext();
        return rows[i][j++];
    }
}
