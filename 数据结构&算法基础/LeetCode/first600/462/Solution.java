class Solution {
    private void swap(int[] a, int i, int j) {
        int x = a[i];
        a[i] = a[j];
        a[j] = x;
    }
    private int median(int[] a) {
        int l = 0, r = a.length - 1, target = a.length / 2;
        while (l < r) {
            int pivot = a[java.util.concurrent.ThreadLocalRandom.current().nextInt(l, r + 1)];
            int i = l, left = l, right = r;
            while (i <= right) {
                if (a[i] < pivot)
                    swap(a, left++, i++);
                else if (a[i] > pivot)
                    swap(a, i, right--);
                else
                    i++;
            }
            if (target < left)
                r = left - 1;
            else if (target > right)
                l = right + 1;
            else
                return pivot;
        }
        return a[l];
    }
    public int minMoves2(int[] nums) {
        int mid = median(nums);
        long ans = 0;
        for (int x : nums)
            ans += Math.abs((long) x - mid);
        return (int) ans;
    }
}
