class Solution {
    int m, n, left;
    unordered_map<int, int> moved;
    mt19937 rng{random_device{}()};
    int value(int i) {
        auto p = moved.find(i);
        return p == moved.end() ? i : p->second;
    }

public:
    Solution(int m, int n) : m(m), n(n), left(m * n) {}
    vector<int> flip() {
        int i = uniform_int_distribution<int>(0, left - 1)(rng);
        int v = value(i);
        --left;
        if (i != left) moved[i] = value(left);
        moved.erase(left);
        return {v / n, v % n};
    }
    void reset() {
        moved.clear();
        left = m * n;
    }
};
