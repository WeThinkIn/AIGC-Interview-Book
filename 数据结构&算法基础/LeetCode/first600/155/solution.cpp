class MinStack {
    vector<pair<int, int>> data;

public:
    MinStack() = default;
    void push(int value) {
        data.emplace_back(value, data.empty() ? value : min(value, getMin()));
    }
    void pop() { data.pop_back(); }
    int top() { return data.back().first; }
    int getMin() { return data.back().second; }
};
