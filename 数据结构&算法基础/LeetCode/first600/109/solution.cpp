class Solution {
    TreeNode* build(ListNode*& p, int n) {
        if (!n) return nullptr;
        auto left = build(p, n / 2);
        auto node = new TreeNode(p->val);
        p = p->next;
        node->left = left;
        node->right = build(p, n - 1 - n / 2);
        return node;
    }

public:
    TreeNode* sortedListToBST(ListNode* head) {
        int n = 0;
        for (auto p = head; p; p = p->next) n++;
        return build(head, n);
    }
};
