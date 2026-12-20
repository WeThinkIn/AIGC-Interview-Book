class MinStack {
    vector<int> data, minimum;

public:
    MinStack() = default;
    void push(int value) {
        data.push_back(value);
        if (minimum.empty() || value <= minimum.back()) minimum.push_back(value);
    }
    void pop() {
        if (data.back() == minimum.back()) minimum.pop_back();
        data.pop_back();
    }
    int top() {
        return data.back();
    }
    int getMin() {
        return minimum.back();
    }
};
