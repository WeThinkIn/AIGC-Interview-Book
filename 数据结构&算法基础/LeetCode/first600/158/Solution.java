public class Solution extends Reader4 {
    private final char[] cache = new char[4];
    private int start, end;
    public int read(char[] buf, int n) {
        int copied = 0;
        while (copied < n) {
            if (start == end) {
                end = read4(cache);
                start = 0;
                if (end == 0) break;
            }
            int take = Math.min(end - start, n - copied);
            System.arraycopy(cache, start, buf, copied, take);
            copied += take;
            start += take;
        }
        return copied;
    }
}
