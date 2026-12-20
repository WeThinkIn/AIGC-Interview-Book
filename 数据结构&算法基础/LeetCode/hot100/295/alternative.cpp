class MedianFinder {
    multiset<int> values;
    multiset<int>::iterator middle;

public:
    MedianFinder() = default;
    void addNum(int num) {
        auto n = values.size();
        values.insert(num);
        if (!n) {
            middle = values.begin();
            return;
        }
        if (n % 2 == 0) {
            if (num >= *middle) ++middle;
        } else if (num < *middle)
            --middle;
    }
    double findMedian() {
        if (values.size() % 2) return *middle;
        return (double(*middle) + *next(middle)) / 2;
    }
};
