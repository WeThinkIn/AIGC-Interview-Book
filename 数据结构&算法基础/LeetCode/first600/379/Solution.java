class PhoneDirectory {
    private final int[] free;
    private final boolean[] used;
    private int len;
    public PhoneDirectory(int maxNumbers) {
        free = new int[maxNumbers];
        used = new boolean[maxNumbers];
        while (maxNumbers > 0)
            free[len++] = --maxNumbers;
    }
    public int get() {
        if (len == 0) return -1;
        int x = free[--len];
        used[x] = true;
        return x;
    }
    public boolean check(int number) {
        return !used[number];
    }
    public void release(int number) {
        if (used[number]) {
            used[number] = false;
            free[len++] = number;
        }
    }
}
