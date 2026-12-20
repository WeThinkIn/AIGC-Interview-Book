class MinStack {
    private static class Node {
        long diff;
        Node prev;
        Node(long d, Node p) {
            diff = d;
            prev = p;
        }
    }
    private Node head;
    private long low;
    public MinStack() {}
    public void push(int val) {
        if (head == null) low = val;
        head = new Node((long) val - low, head);
        if (head.diff < 0) low = val;
    }
    public void pop() {
        if (head.diff < 0) low -= head.diff;
        head = head.prev;
    }
    public int top() {
        return (int) (head.diff < 0 ? low : low + head.diff);
    }
    public int getMin() {
        return (int) low;
    }
}
