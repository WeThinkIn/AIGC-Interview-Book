class Solution {
    public boolean hasPath(int[][] maze, int[] start, int[] destination) {
        int m = maze.length, n = maze[0].length, head = 0, tail = 0;
        int[] q = new int[m * n], seen = new int[m * n];
        int dr[] = {1, 0, 0, -1}, dc[] = {0, -1, 1, 0};
        q[tail++] = start[0] * n + start[1];
        seen[q[0]] = 1;
        while (head < tail) {
            int id = q[head++];
            if (id == destination[0] * n + destination[1]) return true;
            for (int k = 0; k < 4; k++) {
                int r = id / n, c = id % n;
                while (r + dr[k] >= 0 && r + dr[k] < m && c + dc[k] >= 0 && c + dc[k] < n
                    && maze[r + dr[k]][c + dc[k]] == 0) {
                    r += dr[k];
                    c += dc[k];
                }
                int v = r * n + c;
                if (seen[v] == 0) {
                    seen[v] = 1;
                    q[tail++] = v;
                }
            }
        }
        return false;
    }
}
