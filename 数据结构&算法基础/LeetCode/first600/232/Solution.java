class MyQueue {
    private final Deque<Integer> in = new ArrayDeque<>(), out = new ArrayDeque<>();
    private void fill() {
        if (out.isEmpty())
            while (!in.isEmpty())
                out.push(in.pop());
    }
    public void push(int x) {
        in.push(x);
    }
    public int pop() {
        fill();
        return out.pop();
    }
    public int peek() {
        fill();
        return out.element();
    }
    public boolean empty() {
        return in.isEmpty() && out.isEmpty();
    }
}
