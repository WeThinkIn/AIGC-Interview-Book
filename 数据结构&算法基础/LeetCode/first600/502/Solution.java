class Solution {
    public int findMaximizedCapital(int k, int w, int[] profits, int[] capital) {
        int n = profits.length;
        long[] projects = new long[n];
        for (int i = 0; i < n; i++)
            projects[i] = ((long) capital[i] << 32) | profits[i];
        Arrays.sort(projects);
        PriorityQueue<Integer> q = new PriorityQueue<>(Collections.reverseOrder());
        int i = 0;
        while (k-- > 0) {
            while (i < n && (projects[i] >> 32) <= w)
                q.add((int) projects[i++]);
            if (q.isEmpty() || q.peek() == 0) break;
            w += q.remove();
        }
        return w;
    }
}
