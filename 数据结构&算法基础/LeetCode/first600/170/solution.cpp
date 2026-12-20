class TwoSum {
    unordered_map<long long, int> count;

public:
    void add(int number) {
        count[number]++;
    }
    bool find(int value) {
        for (auto [a, c] : count) {
            long long b = value - a;
            if (a == b ? c >= 2 : count.count(b) > 0) return true;
        }
        return false;
    }
};
