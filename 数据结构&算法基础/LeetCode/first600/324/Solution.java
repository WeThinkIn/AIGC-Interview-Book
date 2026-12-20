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
    public void wiggleSort(int[] nums) {
        int n = nums.length, pivot = median(nums), m = n | 1;
        int l = 0, i = 0, r = n - 1;
        while (i <= r) {
            int k = (2 * i + 1) % m;
            if (nums[k] > pivot) {
                swap(nums, k, (2 * (l++) + 1) % m);
                i++;
            } else if (nums[k] < pivot)
                swap(nums, k, (2 * r-- + 1) % m);
            else
                i++;
        }
    }
}
