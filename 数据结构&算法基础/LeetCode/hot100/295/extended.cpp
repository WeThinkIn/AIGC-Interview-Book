class MedianFinder {
    static constexpr int U = 200001;
    vector<int> sums;
    int size = 0;
    int kth(int k) const {
        int at = 0;
        for (int step = 1 << 17; step; step >>= 1) {
            int next = at + step;
            if (next <= U && sums[next] < k) {
                at = next;
                k -= sums[next];
            }
        }
        return at - 100000;
    }

public:
    MedianFinder() : sums(U + 1) {}
    void addNum(int num) {
        ++size;
        for (int i = num + 100001; i <= U; i += i & -i)
            ++sums[i];
    }
    double findMedian() {
        int a = kth((size + 1) / 2);
        if (size % 2) return a;
        return (a + kth(size / 2 + 1)) * 0.5;
    }
};
