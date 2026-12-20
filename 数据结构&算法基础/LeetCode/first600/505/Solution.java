class Solution {
    public int shortestDistance(int[][] maze, int[] start, int[] destination) {
        int m = maze.length, n = maze[0].length, source = start[0] * n + start[1],
            goal = destination[0] * n + destination[1];
        int[] dr = {1, 0, 0, -1}, dc = {0, -1, 1, 0}, dist = new int[m * n];
        Arrays.fill(dist, Integer.MAX_VALUE);
        PriorityQueue<int[]> pq = new PriorityQueue<>((a, b) -> Integer.compare(a[0], b[0]));
        dist[source] = 0;
        pq.add(new int[] {0, source});
        while (!pq.isEmpty()) {
            int[] state = pq.remove();
            int d = state[0], id = state[1];
            if (d != dist[id]) continue;
            if (id == goal) return d;
            for (int k = 0; k < 4; k++) {
                int r = id / n, c = id % n;
                while (r + dr[k] >= 0 && r + dr[k] < m && c + dc[k] >= 0 && c + dc[k] < n
                    && maze[r + dr[k]][c + dc[k]] == 0) {
                    r += dr[k];
                    c += dc[k];
                }
                int v = r * n + c;
                int nd = d + Math.abs(r - id / n) + Math.abs(c - id % n);
                if (nd < dist[v]) {
                    dist[v] = nd;
                    pq.add(new int[] {nd, v});
                }
            }
        }
        return -1;
    }
}
