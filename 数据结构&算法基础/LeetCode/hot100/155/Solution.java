class MinStack {
    private int[] values = new int[16], low = new int[16];
    private int size;
    public MinStack() {}
    public void push(int value) {
        if (size == values.length) {
            values = Arrays.copyOf(values, size * 2);
            low = Arrays.copyOf(low, size * 2);
        }
        values[size] = value;
        low[size] = size == 0 ? value : Math.min(low[size - 1], value);
        size++;
    }
    public void pop() {
        size--;
    }
    public int top() {
        return values[size - 1];
    }
    public int getMin() {
        return low[size - 1];
    }
}
