class Solution {
    private final int m, n;
    private int left;
    private final Map<Integer, Integer> moved = new HashMap<>();
    public Solution(int m, int n) {
        this.m = m;
        this.n = n;
        left = m * n;
    }
    public int[] flip() {
        int i = java.util.concurrent.ThreadLocalRandom.current().nextInt(left);
        int v = moved.getOrDefault(i, i);
        --left;
        if (i != left) moved.put(i, moved.getOrDefault(left, left));
        moved.remove(left);
        return new int[] {v / n, v % n};
    }
    public void reset() {
        moved.clear();
        left = m * n;
    }
}
