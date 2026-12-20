class Solution {
    public int minDistance(int height, int width, int[] tree, int[] squirrel, int[][] nuts) {
        int total = 0, saving = Integer.MIN_VALUE;
        for (int[] p : nuts) {
            int dist = Math.abs(p[0] - tree[0]) + Math.abs(p[1] - tree[1]);
            int first = Math.abs(p[0] - squirrel[0]) + Math.abs(p[1] - squirrel[1]);
            total += 2 * dist;
            saving = Math.max(saving, dist - first);
        }
        return total - saving;
    }
}
