class MedianFinder {
    priority_queue<int> small;
    priority_queue<int, vector<int>, greater<int>> large;

public:
    MedianFinder() = default;
    void addNum(int num) {
        if (small.empty() || num <= small.top())
            small.push(num);
        else
            large.push(num);
        if (small.size() > large.size() + 1) {
            large.push(small.top());
            small.pop();
        } else if (large.size() > small.size()) {
            small.push(large.top());
            large.pop();
        }
    }
    double findMedian() {
        return small.size() == large.size() ? (double(small.top()) + large.top()) / 2
                                            : small.top();
    }
};
