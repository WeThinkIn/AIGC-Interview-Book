class Solution {
public:
    int shortestDistance(vector<vector<int>>& maze, vector<int>& start, vector<int>& destination) {
        int m = maze.size(), n = maze[0].size(), source = start[0] * n + start[1],
            goal = destination[0] * n + destination[1];
        int dr[] = {1, 0, 0, -1}, dc[] = {0, -1, 1, 0};
        vector<int> dist(m * n, INT_MAX);
        using State = pair<int, int>;
        priority_queue<State, vector<State>, greater<State>> pq;
        dist[source] = 0;
        pq.emplace(0, source);
        while (!pq.empty()) {
            auto [d, id] = pq.top();
            pq.pop();
            if (d != dist[id]) continue;
            if (id == goal) return d;
            for (int k = 0; k < 4; k++) {
                int r = id / n, c = id % n;
                while (r + dr[k] >= 0 && r + dr[k] < m && c + dc[k] >= 0 && c + dc[k] < n &&
                       maze[r + dr[k]][c + dc[k]] == 0) {
                    r += dr[k];
                    c += dc[k];
                }
                int v = r * n + c;
                int nd = d + abs(r - id / n) + abs(c - id % n);
                if (nd < dist[v]) {
                    dist[v] = nd;
                    pq.emplace(nd, v);
                }
            }
        }
        return -1;
    }
};
