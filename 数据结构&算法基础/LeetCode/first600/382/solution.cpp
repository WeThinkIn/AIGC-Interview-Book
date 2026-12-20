class Solution {
    vector<int> values;
    mt19937 rng{random_device{}()};

public:
    Solution(ListNode* head) {
        for (auto p = head; p; p = p->next)
            values.push_back(p->val);
    }
    int getRandom() {
        return values[uniform_int_distribution<int>(0, values.size() - 1)(rng)];
    }
};
