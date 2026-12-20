class Solution {
public:
    vector<int> topKFrequent(vector<int>& nums, int k) {
        unordered_map<int, int> freq;
        for (int x : nums) ++freq[x];
        vector<int> out;
        out.reserve(freq.size());
        for (auto& p : freq) out.push_back(p.first);
        if (k < out.size()) {
            nth_element(out.begin(), out.begin() + k, out.end(),
                        [&](int a, int b) { return freq[a] > freq[b]; });
            out.resize(k);
        }
        return out;
    }
};
