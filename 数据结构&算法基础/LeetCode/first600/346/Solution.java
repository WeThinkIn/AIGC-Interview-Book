class MovingAverage {
    private final int[] data;
    private int pos, count;
    private long sum;
    public MovingAverage(int size) {
        data = new int[size];
    }
    public double next(int val) {
        sum += (long) val - data[pos];
        data[pos] = val;
        pos = (pos + 1) % data.length;
        if (count < data.length) count++;
        return (double) sum / count;
    }
}
