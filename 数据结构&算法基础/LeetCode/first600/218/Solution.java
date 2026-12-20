class Solution {
    public List<List<Integer>> getSkyline(int[][] buildings) {
        PriorityQueue<int[]> active = new PriorityQueue<>((a, b) -> Integer.compare(b[2], a[2]));
        List<List<Integer>> ans = new ArrayList<>();
        int i = 0, n = buildings.length, prev = 0;
        while (i < n || !active.isEmpty()) {
            int x = i < n ? buildings[i][0] : Integer.MAX_VALUE;
            if (!active.isEmpty()) x = Math.min(x, active.peek()[1]);
            while (i < n && buildings[i][0] == x)
                active.add(buildings[i++]);
            while (!active.isEmpty() && active.peek()[1] <= x)
                active.poll();
            int h = active.isEmpty() ? 0 : active.peek()[2];
            if (h != prev) {
                ans.add(Arrays.asList(x, h));
                prev = h;
            }
        }
        return ans;
    }
}
