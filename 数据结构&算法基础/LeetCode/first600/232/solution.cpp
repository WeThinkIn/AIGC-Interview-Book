class MyQueue {
    stack<int> in, out;
    void fill() {
        if (out.empty())
            while (!in.empty()) {
                out.push(in.top());
                in.pop();
            }
    }

public:
    void push(int x) {
        in.push(x);
    }
    int pop() {
        fill();
        int v = out.top();
        out.pop();
        return v;
    }
    int peek() {
        fill();
        return out.top();
    }
    bool empty() {
        return in.empty() && out.empty();
    }
};
