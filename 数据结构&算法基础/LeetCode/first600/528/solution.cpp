class Solution {
    vector<int> sum;
    mt19937 rng{random_device{}()};

public:
    Solution(vector<int>& w) : sum(w.size()) {
        partial_sum(w.begin(), w.end(), sum.begin());
    }
    int pickIndex() {
        int k = uniform_int_distribution<int>(1, sum.back())(rng);
        return lower_bound(sum.begin(), sum.end(), k) - sum.begin();
    }
};
