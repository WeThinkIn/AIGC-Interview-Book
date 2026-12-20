class Solution {
    public int findMinMoves(int[] machines) {
        int sum = 0, n = machines.length;
        for (int x : machines)
            sum += x;
        if (sum % n != 0) return -1;
        int flow = 0, best = 0;
        for (int x : machines) {
            int extra = x - sum / n;
            flow += extra;
            best = Math.max(best, Math.max(extra, Math.abs(flow)));
        }
        return best;
    }
}
