class Solution {
    public int maxEnvelopes(int[][] envelopes) {
        Arrays.sort(envelopes,
            (a, b) -> a[0] != b[0] ? Integer.compare(a[0], b[0]) : Integer.compare(b[1], a[1]));
        int[] tail = new int[envelopes.length];
        int size = 0;
        for (int[] e : envelopes) {
            int p = Arrays.binarySearch(tail, 0, size, e[1]);
            if (p < 0) p = -p - 1;
            tail[p] = e[1];
            if (p == size) size++;
        }
        return size;
    }
}
