class Solution {
    private final int[] original;
    public Solution(int[] nums) {
        original = nums.clone();
    }
    public int[] reset() {
        return original.clone();
    }
    public int[] shuffle() {
        int[] a = original.clone();
        var rand = java.util.concurrent.ThreadLocalRandom.current();
        for (int i = a.length - 1; i > 0; i--) {
            int j = rand.nextInt(i + 1), x = a[i];
            a[i] = a[j];
            a[j] = x;
        }
        return a;
    }
}
