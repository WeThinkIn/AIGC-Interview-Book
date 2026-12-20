class Solution {
    public boolean canFinish(int numCourses, int[][] prerequisites) {
        int[] degree = new int[numCourses], head = new int[numCourses],
              next = new int[prerequisites.length], queue = new int[numCourses];
        Arrays.fill(head, -1);
        for (int i = 0; i < prerequisites.length; i++) {
            int[] e = prerequisites[i];
            degree[e[0]]++;
            next[i] = head[e[1]];
            head[e[1]] = i;
        }
        int end = 0;
        for (int i = 0; i < numCourses; i++)
            if (degree[i] == 0)
                queue[end++] = i;
        for (int i = 0; i < end; i++)
            for (int e = head[queue[i]]; e >= 0; e = next[e]) {
                int v = prerequisites[e][0];
                if (--degree[v] == 0)
                    queue[end++] = v;
            }
        return end == numCourses;
    }
}
