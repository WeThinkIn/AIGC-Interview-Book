class Solution {
    public int[] findOrder(int numCourses, int[][] prerequisites) {
        int[] in = new int[numCourses], order = new int[numCourses], size = new int[numCourses];
        for (int[] p : prerequisites) {
            in[p[0]]++;
            size[p[1]]++;
        }
        int[][] after = new int[numCourses][];
        int end = 0;
        for (int i = 0; i < numCourses; i++) {
            after[i] = new int[size[i]];
            if (in[i] == 0) order[end++] = i;
        }
        for (int[] p : prerequisites)
            after[p[1]][--size[p[1]]] = p[0];
        for (int i = 0; i < end; i++)
            for (int v : after[order[i]])
                if (--in[v] == 0) order[end++] = v;
        return end == numCourses ? order : new int[0];
    }
}
