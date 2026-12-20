class MyStack {
    private final Queue<Integer> q = new ArrayDeque<>();
    public void push(int x) {
        int n = q.size();
        q.add(x);
        while (n-- > 0)
            q.add(q.remove());
    }
    public int pop() {
        return q.remove();
    }
    public int top() {
        return q.element();
    }
    public boolean empty() {
        return q.isEmpty();
    }
}
