class MovingAverage {
    vector<int> data;
    int pos = 0, count = 0;
    long long sum = 0;

public:
    MovingAverage(int size) : data(size) {}
    double next(int val) {
        sum += (long long)val - data[pos];
        data[pos] = val;
        pos = (pos + 1) % data.size();
        if (count < data.size()) count++;
        return (double)sum / count;
    }
};
