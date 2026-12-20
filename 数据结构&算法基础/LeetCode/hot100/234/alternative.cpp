class Solution {
public:
    bool isPalindrome(ListNode* head) {
        vector<unsigned char> data;
        for (auto p = head; p; p = p->next)
            data.push_back(static_cast<unsigned char>(p->val));
        for (size_t i = 0; i < data.size() / 2; ++i)
            if (data[i] != data[data.size() - 1 - i]) return false;
        return true;
    }
};
