class Solution {
    private final int[] sum;
    public Solution(int[] w) {
        sum = w.clone();
        for (int i = 1; i < sum.length; i++)
            sum[i] += sum[i - 1];
    }
    public int pickIndex() {
        int k = java.util.concurrent.ThreadLocalRandom.current().nextInt(sum[sum.length - 1]) + 1;
        int i = Arrays.binarySearch(sum, k);
        return i < 0 ? ~i : i;
    }
}
