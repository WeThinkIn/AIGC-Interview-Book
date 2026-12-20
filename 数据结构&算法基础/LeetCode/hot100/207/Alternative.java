class Solution {
    public boolean canFinish(int numCourses, int[][] prerequisites) {
        int m = prerequisites.length;
        int[] start = new int[numCourses], next = new int[m], degree = new int[numCourses],
              q = new int[numCourses];
        Arrays.fill(start, -1);
        for (int i = 0; i < m; i++) {
            int x = prerequisites[i][0], y = prerequisites[i][1];
            next[i] = start[y];
            start[y] = i;
            degree[x]++;
        }
        int front = 0, back = 0;
        for (int i = 0; i < numCourses; i++)
            if (degree[i] == 0) q[back++] = i;
        while (front < back) {
            for (int i = start[q[front++]]; i != -1; i = next[i]) {
                int v = prerequisites[i][0];
                if (--degree[v] == 0) q[back++] = v;
            }
        }
        return back == numCourses;
    }
}
