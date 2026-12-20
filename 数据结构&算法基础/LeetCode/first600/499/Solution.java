class Solution {
    public String findShortestWay(int[][] maze, int[] ball, int[] hole) {
        int m = maze.length, n = maze[0].length, source = ball[0] * n + ball[1],
            goal = hole[0] * n + hole[1];
        int[] dr = {1, 0, 0, -1}, dc = {0, -1, 1, 0}, dist = new int[m * n];
        Arrays.fill(dist, Integer.MAX_VALUE);
        String[] best = new String[m * n];
        record State(int d, String path, int id) {}
        PriorityQueue<State> pq =
            new PriorityQueue<>(Comparator.comparingInt(State::d).thenComparing(State::path));
        dist[source] = 0;
        best[source] = "";
        pq.add(new State(0, "", source));
        while (!pq.isEmpty()) {
            State top = pq.remove();
            int d = top.d(), id = top.id();
            String path = top.path();
            if (dist[id] != d || !path.equals(best[id])) continue;
            if (id == goal) return path;
            for (int k = 0; k < 4; k++) {
                int r = id / n, c = id % n;
                while (r + dr[k] >= 0 && r + dr[k] < m && c + dc[k] >= 0 && c + dc[k] < n
                    && maze[r + dr[k]][c + dc[k]] == 0) {
                    r += dr[k];
                    c += dc[k];
                    if (r * n + c == goal) break;
                }
                int v = r * n + c;
                if (v == id) continue;
                int nd = d + Math.abs(r - id / n) + Math.abs(c - id % n);
                if (nd > dist[v]) continue;
                String next = path + "dlru".charAt(k);
                if (nd < dist[v] || next.compareTo(best[v]) < 0) {
                    dist[v] = nd;
                    best[v] = next;
                    pq.add(new State(nd, next, v));
                }
            }
        }
        return "impossible";
    }
}
