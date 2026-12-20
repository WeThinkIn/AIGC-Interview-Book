class MedianFinder {
    private final PriorityQueue<Integer> small = new PriorityQueue<>(Comparator.reverseOrder()),
                                         large = new PriorityQueue<>();
    public MedianFinder() {}
    public void addNum(int num) {
        if (small.isEmpty() || num <= small.peek())
            small.offer(num);
        else
            large.offer(num);
        if (small.size() > large.size() + 1)
            large.offer(small.poll());
        else if (large.size() > small.size())
            small.offer(large.poll());
    }
    public double findMedian() {
        return small.size() == large.size() ? ((double) small.peek() + large.peek()) / 2
                                            : small.peek();
    }
}
